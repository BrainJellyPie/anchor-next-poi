"""Fit the mobility mixture of one city and score every validation and test query.

Validation scores are cross-fitted: the queries are split into two halves, and
the weights that score one half are fit on the other half.  Test scores use
weights fit on all validation queries.

    python scripts/build_candidates.py --data-root data --city NYC --out outputs

Writes to <out>/<city>/:
    scores_val.npy, scores_test.npy          mixture probabilities, one row per query
    personal_{split}.npy, collective_{split}.npy
                                             top places by the personal / collective experts
    mixture.json                             weights and the chosen scheme
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchor.data import CityData  # noqa: E402
from anchor.experts import COLLECTIVE, PERSONAL, MobilityStats, expert_matrix  # noqa: E402
from anchor.metrics import summary  # noqa: E402
from anchor.mixture import Mixture, ValidationSet  # noqa: E402


def restricted(w, mask, fallback):
    v = w * mask
    if v.sum() <= 0:
        v = fallback * mask
    return v / v.sum()


def score_split(instances, stats, pick_mixture, n_places, depth):
    scores = np.zeros((len(instances), n_places), dtype=np.float32)
    personal = np.zeros((len(instances), depth), dtype=np.int32)
    collective = np.zeros((len(instances), depth), dtype=np.int32)
    ranks = []
    for i, inst in enumerate(instances):
        mix = pick_mixture(i)
        E, _, g = expert_matrix(inst, stats)
        w = mix.weights(g)
        s = w @ E
        scores[i] = s
        ranks.append(int((s > s[inst.target]).sum()))
        for out, mask in ((personal, PERSONAL), (collective, COLLECTIVE)):
            r = restricted(w, mask, mix.w_global) @ E
            out[i] = np.argsort(-r, kind="stable")[:depth]
    return scores, personal, collective, ranks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--city", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--depth", type=int, default=50, help="length of the stored personal/collective rankings")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    data = CityData(args.data_root, args.city)
    stats = MobilityStats(data.frames["train"], data)
    val, test = data.instances("val"), data.instances("test")
    print(f"{args.city}: {data.n_places} places, {len(val)} validation and {len(test)} test queries")

    vs = ValidationSet(val, stats)
    print("mixture fit on all validation queries")
    full = Mixture.fit(vs, verbose=True)

    fold = np.random.default_rng(args.seed).permutation(len(val)) % args.folds
    fold_mix = []
    for f in range(args.folds):
        print(f"mixture fit for validation fold {f + 1}/{args.folds}")
        fold_mix.append(Mixture.fit(vs.subset(np.where(fold != f)[0]), verbose=True))
    del vs

    out_dir = os.path.join(args.out, args.city)
    os.makedirs(out_dir, exist_ok=True)
    for split, inst, pick in (("val", val, lambda i: fold_mix[fold[i]]), ("test", test, lambda i: full)):
        scores, personal, collective, ranks = score_split(inst, stats, pick, data.n_places, args.depth)
        np.save(os.path.join(out_dir, f"scores_{split}.npy"), scores)
        np.save(os.path.join(out_dir, f"personal_{split}.npy"), personal)
        np.save(os.path.join(out_dir, f"collective_{split}.npy"), collective)
        m = summary(ranks)
        print(f"mixture on {split}: " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))

    with open(os.path.join(out_dir, "mixture.json"), "w") as f:
        json.dump({"city": args.city, "n_places": data.n_places, "full": full.to_dict(),
                   "folds": [m.to_dict() for m in fold_mix], "val_fold": fold.tolist()}, f)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
