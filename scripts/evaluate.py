"""Accuracy of rankings on the test queries of one city, with paired tests.

Systems:
    mixture                      the mobility mixture
    llm:<backbone>:<variant>     an LLM list from query_llm.py
    fused:<name>                 a fused ranking from fit_fusion.py

    python scripts/evaluate.py --data-root data --city NYC --out outputs \
        --systems llm:haiku:free fused:anchor-haiku mixture --by-target-type

All systems are compared on the queries that every system answers.  The first
system is the reference of the paired bootstrap and McNemar tests.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchor import store  # noqa: E402
from anchor.data import CityData  # noqa: E402
from anchor.metrics import mcnemar, paired_bootstrap, rank_in_list, summary  # noqa: E402

TARGET_TYPES = ("trip", "recent", "older", "new")


def target_type(data, inst, recent=40):
    if inst.target in set(int(p) for p in inst.prefix):
        return "trip"
    hist = data.history[inst.user][0]
    if inst.target in set(hist[-recent:].tolist()):
        return "recent"
    return "older" if inst.target in set(hist.tolist()) else "new"


def load_system(name, args, data, queries):
    if name == "mixture":
        scores = store.scores(args.out, args.city, args.split)
        return {q: rank_in_list(np.argsort(-np.asarray(scores[q]), kind="stable")[:100], inst.target)
                for q, inst in enumerate(queries)}
    kind, rest = name.split(":", 1)
    if kind == "llm":
        backbone, variant = rest.split(":", 1)
        rows = store.read_rankings(store.llm_file(args.out, args.city, backbone, args.split, variant))
    elif kind == "fused":
        rows = store.read_rankings(store.fused_file(args.out, args.city, rest, args.split))
    else:
        raise ValueError(f"unknown system {name!r}")
    return {q: rank_in_list(r, queries[q].target) for q, r in rows.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--by-target-type", action="store_true")
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()

    data = CityData(args.data_root, args.city)
    queries = data.instances(args.split)
    systems = {s: load_system(s, args, data, queries) for s in args.systems}
    common = sorted(set.intersection(*(set(r) for r in systems.values())))
    if not common:
        sys.exit("the systems share no queries")
    print(f"{args.city} {args.split}: {len(common)} queries")

    ranks = {s: np.array([r[q] for q in common]) for s, r in systems.items()}
    width = max(len(s) for s in ranks)
    for s, r in ranks.items():
        print(f"  {s:{width}s}  " + "  ".join(f"{k} {v:.4f}" for k, v in summary(r).items()))

    ref = args.systems[0]
    for s in args.systems[1:]:
        a, b = ranks[ref] < 1, ranks[s] < 1
        d, lo, hi = paired_bootstrap(a, b, args.resamples)
        print(f"  Acc@1 {s} - {ref}: {100 * d:+.2f} points, 95% interval [{100 * lo:+.2f}, {100 * hi:+.2f}], "
              f"McNemar p = {mcnemar(a, b):.2g}")

    if args.by_target_type:
        types = np.array([target_type(data, queries[q]) for q in common])
        for t in TARGET_TYPES:
            m = types == t
            if not m.any():
                continue
            print(f"  {t} targets ({m.mean():.1%} of queries)")
            for s, r in ranks.items():
                print(f"    {s:{width}s}  Acc@1 {(r[m] < 1).mean():.4f}  Acc@10 {(r[m] < 10).mean():.4f}")


if __name__ == "__main__":
    main()
