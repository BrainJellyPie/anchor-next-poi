"""Evidence fusion with a conditional logit.

For a query x the candidate set S(x) is the union of the top-10 places of each
LLM list and the top-30 places of the mixture.  Each candidate gets three
features per LLM list and ten features from the statistics, and a conditional
logit over S(x) is fit on validation queries pooled over cities.
"""
import json

import numpy as np
from scipy.optimize import minimize

LIST_FEATURES = ("reciprocal rank", "in list", "reciprocal rank x mixture confidence")
STAT_FEATURES = ("log mixture probability", "mixture reciprocal rank", "in current trip", "is current place",
                 "log(1 + past visits)", "in last 40 check-ins", "log(1 + distance km)",
                 "log mixture probability x mixture confidence", "in mixture top 12",
                 "mixture reciprocal rank x never visited")


def feature_names(list_names):
    names = [f"{name}: {f}" for name in list_names for f in LIST_FEATURES]
    return names + list(STAT_FEATURES)


def candidate_features(lists, scores, inst, data, list_depth=10, mixture_depth=30, recent=40):
    """Return (candidates, X) for one query.

    lists   one ranked list of place indices per LLM view (may be empty)
    scores  mixture probabilities over all places
    """
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), dtype=np.int64)
    rank[order] = np.arange(len(scores))
    cands = []
    for lst in lists:
        cands.extend(lst[:list_depth])
    cands.extend(order[:mixture_depth].tolist())
    cands = np.array(list(dict.fromkeys(int(c) for c in cands)))

    kappa = float(scores[order[0]])
    current = int(inst.prefix[-1])
    trip = set(int(p) for p in inst.prefix)
    visits = data.visit_counts(inst.user)[cands]
    last = set(p for p, _ in data.recent_history(inst.user, recent))
    dist = data.distance_km(current)[cands]

    cols = []
    for lst in lists:
        pos = {int(p): i for i, p in enumerate(lst[:list_depth])}
        rr = np.array([1.0 / (pos[c] + 1) if c in pos else 0.0 for c in cands])
        cols += [rr, (rr > 0).astype(float), rr * kappa]
    logp = np.log(np.maximum(scores[cands], 1e-12))
    mrr = 1.0 / (rank[cands] + 1)
    in_trip = np.array([c in trip for c in cands], dtype=float)
    new = ((visits == 0) & (in_trip == 0)).astype(float)
    cols += [logp, mrr, in_trip, (cands == current).astype(float), np.log1p(visits),
             np.array([c in last for c in cands], dtype=float), np.log1p(dist),
             logp * kappa, (rank[cands] < 12).astype(float), mrr * new]
    return cands, np.stack(cols, axis=1)


class ConditionalLogit:
    def __init__(self, names, l2=1e-2):
        self.names, self.l2 = list(names), l2
        self.w = self.mean = self.std = None

    def fit(self, groups, maxiter=500):
        """groups: list of (X, index of the target row)."""
        allx = np.concatenate([X for X, _ in groups])
        self.mean = allx.mean(0)
        self.std = allx.std(0)
        self.std[self.std < 1e-8] = 1.0
        Z = [((X - self.mean) / self.std, y) for X, y in groups]

        def loss(w):
            f, g = 0.0, np.zeros_like(w)
            for X, y in Z:
                s = X @ w
                s -= s.max()
                p = np.exp(s)
                p /= p.sum()
                f -= np.log(p[y] + 1e-300)
                g += X.T @ p - X[y]
            n = len(Z)
            return f / n + self.l2 * w @ w, g / n + 2 * self.l2 * w

        res = minimize(loss, np.zeros(allx.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        self.w = res.x
        return self

    def score(self, X):
        return ((X - self.mean) / self.std) @ self.w

    def to_dict(self):
        return {"features": self.names, "l2": self.l2, "weights": self.w.tolist(),
                "mean": self.mean.tolist(), "std": self.std.tolist()}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        m = cls(d["features"], d["l2"])
        m.w, m.mean, m.std = np.array(d["weights"]), np.array(d["mean"]), np.array(d["std"])
        return m
