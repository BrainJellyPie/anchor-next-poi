"""Fit the evidence fusion on validation queries and rank the test queries.

ANCHOR with one backbone fuses its free and anchored lists:

    python scripts/fit_fusion.py --data-root data --cities NYC TKY CA \
        --lists haiku:free haiku:anchored --name anchor-haiku --out outputs

The ensemble fuses the two lists of every backbone:

    python scripts/fit_fusion.py --data-root data --cities NYC TKY CA \
        --lists haiku:free haiku:anchored gpt:free gpt:anchored qwen:free qwen:anchored \
        --name anchor-ensemble --out outputs

Without --lists the fusion uses the statistics alone ("fused mixture").  The
weights are fit on the validation queries of all given cities together, using
the queries that have an answer for every list.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchor import store  # noqa: E402
from anchor.data import CityData  # noqa: E402
from anchor.fusion import ConditionalLogit, candidate_features, feature_names  # noqa: E402
from anchor.metrics import rank_in_list, summary  # noqa: E402


def load_lists(out, city, split, lists):
    return [store.read_rankings(store.llm_file(out, city, b, split, v)) for b, v in lists]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cities", nargs="+", required=True)
    ap.add_argument("--lists", nargs="*", default=[], help="backbone:variant pairs")
    ap.add_argument("--name", required=True)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    lists = [tuple(x.split(":", 1)) for x in args.lists]

    datasets = {c: CityData(args.data_root, c) for c in args.cities}

    groups = []
    for city, data in datasets.items():
        queries = data.instances("val")
        scores = store.scores(args.out, city, "val")
        answers = load_lists(args.out, city, "val", lists)
        usable = [q for q in range(len(queries)) if all(q in a for a in answers)] if lists else range(len(queries))
        kept = 0
        for q in usable:
            cands, X = candidate_features([a[q] for a in answers], np.asarray(scores[q]), queries[q], data)
            pos = np.where(cands == queries[q].target)[0]
            if len(pos):
                groups.append((X, int(pos[0])))
                kept += 1
        print(f"{city}: {len(usable)} validation queries with all lists, {kept} with the target among the candidates")
    if not groups:
        sys.exit("no validation queries to fit on")

    model = ConditionalLogit(feature_names([f"{b}:{v}" for b, v in lists]), l2=args.l2).fit(groups)
    os.makedirs(os.path.join(args.out, "fusion"), exist_ok=True)
    model.save(os.path.join(args.out, "fusion", f"{args.name}.json"))

    results = {}
    for city, data in datasets.items():
        queries = data.instances("test")
        scores = store.scores(args.out, city, "test")
        answers = load_lists(args.out, city, "test", lists)
        path = store.fused_file(args.out, city, args.name, "test")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ranks, missing = [], 0
        with open(path, "w") as f:
            for q, inst in enumerate(queries):
                if lists and not all(q in a for a in answers):
                    missing += 1
                    continue
                cands, X = candidate_features([a[q] for a in answers], np.asarray(scores[q]), inst, data)
                order = cands[np.argsort(-model.score(X), kind="stable")]
                ranking = order[:20].tolist()
                ranks.append(rank_in_list(order, inst.target))
                f.write(json.dumps({"query": q, "ranking": ranking, "target": inst.target}) + "\n")
        results[city] = summary(ranks)
        note = f" ({missing} test queries lack an LLM answer)" if missing else ""
        print(f"{city} test, {len(ranks)} queries{note}: " + "  ".join(f"{k} {v:.4f}" for k, v in results[city].items()))
    if len(results) > 1:
        mean = {k: float(np.mean([r[k] for r in results.values()])) for k in next(iter(results.values()))}
        print("mean over cities: " + "  ".join(f"{k} {v:.4f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
