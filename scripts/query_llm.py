"""Ask a frozen LLM for the next place of each query with one prompt variant.

    python scripts/query_llm.py --data-root data --city NYC --split test \
        --backbone haiku --variant anchored --out outputs

Answers are appended to <out>/<city>/llm/<backbone>/<split>_<variant>.jsonl.
Queries that already have an answer in that file are skipped, so the command
can be repeated after an interruption.  Use --limit to draw a random sample of
queries (the validation queries for fitting the fusion are such a sample), and
--show-prompt to print one prompt without contacting any API.
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchor import store  # noqa: E402
from anchor.data import CityData  # noqa: E402
from anchor.prompts import VARIANTS, build_prompt, parse_answer  # noqa: E402


def sample_queries(n, limit, seed):
    if not limit or limit >= n:
        return list(range(n))
    return sorted(np.random.default_rng(seed).choice(n, limit, replace=False).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--backbone", default="haiku")
    ap.add_argument("--model", help="override the model name of the backbone")
    ap.add_argument("--variant", choices=VARIANTS, default="anchored")
    ap.add_argument("--size", type=int, help="number of listed candidates (anchored 20, hints 12, nearest 20)")
    ap.add_argument("--limit", type=int, help="random sample of this many queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--show-prompt", action="store_true", help="print the first prompt and exit")
    args = ap.parse_args()

    data = CityData(args.data_root, args.city)
    queries = data.instances(args.split)
    scores = store.scores(args.out, args.city, args.split)
    personal = store.ranking_lists(args.out, args.city, args.split, "personal")
    collective = store.ranking_lists(args.out, args.city, args.split, "collective")
    if len(scores) != len(queries):
        sys.exit("the stored mixture scores do not match the queries; build the candidates again")

    def prompt(q):
        ranking = np.argsort(-np.asarray(scores[q]), kind="stable")[:50]
        return build_prompt(args.variant, data, queries[q], ranking, key=q, size=args.size,
                            personal=personal[q], collective=collective[q])

    selected = sample_queries(len(queries), args.limit, args.seed)
    if args.show_prompt:
        print(prompt(selected[0]))
        return

    from anchor.llm import Client  # imported here so that --show-prompt needs no API key
    client = Client(args.backbone, model=args.model)
    path = store.llm_file(args.out, args.city, args.backbone, args.split, args.variant)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = store.read_jsonl(path)
    pending = [q for q in selected if q not in done]
    print(f"{args.city} {args.split} {args.backbone} {args.variant}: {len(selected)} queries, {len(pending)} to ask")

    lock = threading.Lock()
    hits = []

    def ask(q):
        text, usage = client.complete(prompt(q))
        ranking = parse_answer(text, data.n_places)
        row = {"query": q, "ranking": ranking, "target": queries[q].target, "answer_tail": text[-300:], "usage": usage}
        with lock:
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            hits.append(bool(ranking) and ranking[0] == queries[q].target)
            if len(hits) % 100 == 0:
                print(f"  {len(hits)}/{len(pending)} answered, Acc@1 so far {np.mean(hits):.4f}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(ask, pending))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
