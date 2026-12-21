"""Context-gated mixture of the mobility experts.

The weights of the 33 experts are fit by EM on the likelihood of validation
targets.  Three weighting schemes are compared on validation data and the best
one is kept for each city:

  global  one weight vector for all queries
  gated   one weight vector per context group (groups with fewer than
          `min_group` queries use the global weights)
  tuned   the global weights refined by coordinate ascent on the
          validation objective 0.5 * Acc@1 + 0.5 * MRR
"""
import numpy as np

from .experts import NAMES, expert_matrix

SCHEMES = ("global", "gated", "tuned")


def em(P, iters=300):
    """Mixture weights that maximise sum_i log sum_k w_k P[i, k]."""
    w = np.ones(P.shape[1]) / P.shape[1]
    for _ in range(iters):
        R = P * w[None, :]
        R /= R.sum(1, keepdims=True)
        w = R.mean(0)
    return w


class ValidationSet:
    """Expert probabilities of validation queries, kept on a small candidate set."""

    def __init__(self, instances, stats, top=25, use_target_time=True):
        self.P, self.gates, self.slices = [], [], []
        for inst in instances:
            E, _, g = expert_matrix(inst, stats, use_target_time)
            self.P.append(E[:, inst.target].copy())
            self.gates.append(g)
            # union of each expert's top places and the target keeps memory small
            idx = np.unique(np.concatenate([np.argpartition(-E, top, axis=1)[:, :top].ravel(), [inst.target]]))
            self.slices.append((E[:, idx].astype(np.float32), int(np.searchsorted(idx, inst.target))))
        self.P = np.array(self.P)

    def subset(self, rows):
        out = ValidationSet.__new__(ValidationSet)
        out.P = self.P[rows]
        out.gates = [self.gates[i] for i in rows]
        out.slices = [self.slices[i] for i in rows]
        return out


def _objective(ranks):
    return 0.5 * float((ranks < 1).mean()) + 0.5 * float((1.0 / (ranks + 1)).mean())


class Mixture:
    def __init__(self, w_global, w_gated, w_tuned, scheme):
        self.w_global, self.w_gated, self.w_tuned, self.scheme = w_global, w_gated, w_tuned, scheme

    def weights(self, gate):
        if self.scheme == "global":
            return self.w_global
        if self.scheme == "gated":
            return self.w_gated.get(gate, self.w_global)
        return self.w_tuned

    def to_dict(self):
        return {
            "scheme": self.scheme,
            "experts": NAMES,
            "global": self.w_global.tolist(),
            "tuned": self.w_tuned.tolist(),
            "gated": [{"gate": list(g), "weights": w.tolist()} for g, w in sorted(self.w_gated.items())],
        }

    @classmethod
    def fit(cls, vs, min_group=80, tune_rounds=2, verbose=False):
        w_global = em(vs.P)
        w_gated = {}
        for g in set(vs.gates):
            m = np.array([x == g for x in vs.gates])
            w_gated[g] = em(vs.P[m]) if m.sum() >= min_group else w_global

        def ranks_for(weight_fn):
            r = []
            for (Es, pos), g in zip(vs.slices, vs.gates):
                s = weight_fn(g).astype(np.float32) @ Es
                r.append(int((s > s[pos]).sum()))
            return np.array(r)

        best_w, best = w_global.copy(), _objective(ranks_for(lambda g: w_global))
        for _ in range(tune_rounds):
            for k in range(len(w_global)):
                for mult in (0.0, 0.4, 2.5, 6.0):
                    w2 = best_w.copy()
                    w2[k] *= mult
                    if w2.sum() == 0:
                        continue
                    w2 /= w2.sum()
                    o = _objective(ranks_for(lambda g: w2))
                    if o > best + 1e-5:
                        best, best_w = o, w2
        scores = {
            "global": _objective(ranks_for(lambda g: w_global)),
            "gated": _objective(ranks_for(lambda g: w_gated.get(g, w_global))),
            "tuned": best,
        }
        scheme = max(SCHEMES, key=lambda s: scores[s])
        if verbose:
            print("  validation objective " + ", ".join(f"{s} {scores[s]:.4f}" for s in SCHEMES) + f"; using {scheme}")
        return cls(w_global, w_gated, best_w, scheme)
