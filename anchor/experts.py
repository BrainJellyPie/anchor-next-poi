"""Count-based mobility experts.

Every expert is a distribution over all known places for a query
(user, history, current trip, time of the next check-in).  The 33 experts fall
into five families: user habit, user sequence, current trip, collective flow,
and geography and popularity.
"""
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

EXPERTS = [
    # name, family
    ("visits, recency weighted", "habit"),
    ("visits at this time of day", "habit"),
    ("visits x proximity", "habit"),
    ("user transitions from current place", "sequence"),
    ("user co-occurrence in trips", "sequence"),
    ("user category transitions", "sequence"),
    ("similar users", "collective"),
    ("all-user transitions", "collective"),
    ("all-user transitions, 1 and 2 hops", "collective"),
    ("all-user co-occurrence in trips", "collective"),
    ("proximity x popularity", "geo-popularity"),
    ("popularity at this hour", "geo-popularity"),
    ("category transitions", "collective"),
    ("earlier places of the trip", "trip"),
    ("density around user activity centres", "habit"),
    ("all-user transitions by time gap", "collective"),
    ("user categories at this hour", "habit"),
    ("last 10 check-ins", "habit"),
    ("last 40 check-ins", "habit"),
    ("last 40 check-ins at this hour", "habit"),
    ("last week at this hour and weekday", "habit"),
    ("places after current place in history", "sequence"),
    ("places after current place at this hour", "sequence"),
    ("time since last visit", "habit"),
    ("stay at current place", "trip"),
    ("return to previous place", "trip"),
    ("return to trip start", "trip"),
    ("trip places x visits", "trip"),
    ("trip places x visits at this hour", "trip"),
    ("second-order user transitions", "sequence"),
    ("place after the latest visit to current place", "sequence"),
    ("places after current place, recent first", "sequence"),
    ("uniform", "geo-popularity"),
]
NAMES = [e[0] for e in EXPERTS]
FAMILY = np.array([e[1] for e in EXPERTS])
PERSONAL = np.isin(FAMILY, ["habit", "sequence", "trip"])
COLLECTIVE = np.isin(FAMILY, ["collective", "geo-popularity"])

_h = np.arange(24)
_hd = np.minimum(np.abs(_h[:, None] - _h[None, :]), 24 - np.abs(_h[:, None] - _h[None, :]))
HOUR_KERNEL = np.exp(-0.5 * (_hd / 1.5) ** 2)


def _hour(x):
    return np.minimum((np.asarray(x) * 24).astype(int), 23)


def _sparse(counter, n):
    if not counter:
        return sp.csr_matrix((n, n))
    keys = np.array(list(counter.keys()))
    vals = np.array(list(counter.values()), dtype=float)
    return sp.csr_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(n, n))


def _row(m, i, n):
    v = np.zeros(n)
    a, b = m.indptr[i], m.indptr[i + 1]
    v[m.indices[a:b]] = m.data[a:b]
    return v


class MobilityStats:
    """Counts from training check-ins that the experts read."""

    def __init__(self, frame, data, n_neighbors=30):
        n, cat, ncat = data.n_places, data.category, data.n_categories
        self.data = data
        self.U = {u: (g["p"].values, g["norm_in_day_time"].values.astype(float), g["day_of_week"].values, g["ts"].values)
                  for u, g in frame.groupby("user_id", sort=False)}
        self.n_hist = {u: len(v[0]) for u, v in self.U.items()}

        g1, gco, g1_short, g1_long = Counter(), Counter(), Counter(), Counter()
        self.user_cat_hour = defaultdict(lambda: np.zeros((ncat, 24)))
        self.user_next, self.user_cooc, self.user_cat_next = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        cat_next = np.zeros((ncat, ncat))
        for (u, _), g in frame.groupby(["user_id", "trajectory_id"], sort=False):
            s, t = g["p"].values, g["ts"].values
            np.add.at(self.user_cat_hour[u], (cat[s], _hour(g["norm_in_day_time"].values)), 1.0)
            for i in range(len(s) - 1):
                g1[(s[i], s[i + 1])] += 1
                (g1_short if t[i + 1] - t[i] < 3600 else g1_long)[(s[i], s[i + 1])] += 1
                self.user_next[(u, s[i])][s[i + 1]] += 1
                self.user_cat_next[(u, cat[s[i]])][cat[s[i + 1]]] += 1
                cat_next[cat[s[i]], cat[s[i + 1]]] += 1
                for j in range(i + 1, min(len(s), i + 6)):
                    gco[(s[i], s[j])] += 1.0 / (j - i)
                    self.user_cooc[(u, s[i])][s[j]] += 1.0 / (j - i)

        self.G1, self.GCO = _sparse(g1, n), _sparse(gco, n)
        self.G1_short, self.G1_long = _sparse(g1_short, n), _sparse(g1_long, n)
        rs = np.asarray(self.G1.sum(1)).ravel()
        rs[rs == 0] = 1
        g1n = sp.diags(1.0 / rs) @ self.G1
        self.lowpass = (g1n + 0.5 * (g1n @ g1n)).tocsr()

        p = frame["p"].values
        self.pop = np.bincount(p, minlength=n).astype(float)
        ph = np.zeros((24, n))
        np.add.at(ph, (_hour(frame["norm_in_day_time"].values), p), 1.0)
        self.pop_hour = HOUR_KERNEL @ ph
        self.cat_next = cat_next / np.maximum(cat_next.sum(1, keepdims=True), 1)
        cp = np.zeros(ncat)
        np.add.at(cp, cat, self.pop)
        self.p_in_cat = self.pop / np.maximum(cp[cat], 1)

        # user-user similarity on log visit counts, top neighbors only
        users = sorted(self.U)
        self.user_index = {u: i for i, u in enumerate(users)}
        r = np.concatenate([np.full(len(self.U[u][0]), i) for i, u in enumerate(users)])
        c = np.concatenate([self.U[u][0] for u in users])
        m = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(users), n))
        m.sum_duplicates()
        m.data = np.log1p(m.data)
        norm = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
        norm[norm == 0] = 1
        mn = sp.diags(1.0 / norm) @ m
        sim = (mn @ mn.T).toarray()
        np.fill_diagonal(sim, 0)
        k = min(n_neighbors, sim.shape[1])
        sim[sim < np.sort(sim, axis=1)[:, -k][:, None]] = 0
        self.similar_users = (sp.csr_matrix(sim) @ m).tocsr()


def expert_matrix(inst, st, use_target_time=True):
    """Return (E, d, gate): E is (33, n) with rows summing to one, d the distance in km
    from the current place, and gate the context group of the query."""
    data = st.data
    n, cat, ncat = data.n_places, data.category, data.n_categories
    u, pre, tod, dow, ts = inst.user, inst.prefix, inst.tod, inst.dow, inst.ts
    bw, gap_bin = 1.0, 0
    if use_target_time:
        tod, dow = inst.target_tod, inst.target_dow
        gap = max((inst.target_ts - ts) / 3600.0, 0.0)
        bw = float(np.clip(0.3 + 2.0 * gap, 0.3, 20.0))
        gap_bin = 0 if gap < 1 else (1 if gap < 6 else 2)
    c = pre[-1]
    P, T, D, S = st.U[u]
    ok = S < ts                                   # strictly earlier check-ins only
    P, T, D, S = P[ok], T[ok], D[ok], S[ok]
    w = np.exp(-(ts - S) / (60.0 * 86400))
    d = data.distance_km(c)
    hour = min(int(tod * 24), 23)

    e = [np.bincount(P, weights=w, minlength=n)]
    dt = np.abs(T - tod)
    dt = np.minimum(dt, 1 - dt)
    weekend_match = np.where((D >= 5) == (dow >= 5), 1.0, 0.5)
    e.append(np.bincount(P, weights=w * np.exp(-0.5 * (dt / (1.5 / 24)) ** 2) * weekend_match, minlength=n))
    e.append(e[0] * np.exp(-d / (2.0 * bw)))
    v = np.zeros(n)
    for b, cnt in st.user_next.get((u, c), {}).items():
        v[b] = cnt
    e.append(v)
    v = np.zeros(n)
    for i, a in enumerate(pre[::-1][:5]):
        for b, cnt in st.user_cooc.get((u, a), {}).items():
            v[b] += cnt / (i + 1)
    e.append(v)
    cc = np.zeros(ncat)
    for b, cnt in st.user_cat_next.get((u, cat[c]), {}).items():
        cc[b] = cnt
    e.append(cc[cat] * (e[0] + 0.01 * st.p_in_cat))
    e.append(_row(st.similar_users, st.user_index[u], n))
    e.append(_row(st.G1, c, n))
    e.append(_row(st.lowpass, c, n))
    v = np.zeros(n)
    for i, a in enumerate(pre[::-1][:5]):
        v += _row(st.GCO, a, n) / (i + 1)
    e.append(v)
    e.append(np.exp(-d / bw) * np.sqrt(st.pop))
    e.append(st.pop_hour[hour])
    e.append(st.cat_next[cat[c]][cat] * st.p_in_cat)
    v = np.zeros(n)
    v[pre[:-1]] = 1
    e.append(v)
    centres, inv = np.unique(P, return_inverse=True)       # kernel density around the user's main places
    cw = np.bincount(inv, weights=w) if len(P) else np.zeros(0)
    kde = np.zeros(n)
    for j in np.argsort(-cw)[:40]:
        kde += cw[j] * np.exp(-data.distance_km(centres[j]) / 0.5)
    e.append(kde * np.sqrt(st.pop))
    if use_target_time:
        e.append(_row(st.G1_short if gap_bin == 0 else st.G1_long, c, n))
    else:
        e.append(_row(st.G1, c, n))
    uc = st.user_cat_hour[u] @ HOUR_KERNEL[hour] if u in st.user_cat_hour else np.zeros(ncat)
    e.append(uc[cat] * (e[0] + 0.02 * st.p_in_cat))
    kt = np.exp(-0.5 * (dt / (1.5 / 24)) ** 2)
    e.append(np.bincount(P[-10:], minlength=n).astype(float))
    e.append(np.bincount(P[-40:], minlength=n).astype(float))
    e.append(np.bincount(P[-40:], weights=kt[-40:], minlength=n))
    w7 = np.exp(-(ts - S) / (7.0 * 86400))
    e.append(np.bincount(P, weights=w7 * kt * np.where(D == dow, 1.0, 0.4), minlength=n))
    v, v2 = np.zeros(n), np.zeros(n)
    if len(P) > 1:
        hit = np.where(P[:-1] == c)[0]
        if len(hit):
            np.add.at(v, P[hit + 1], w[hit + 1])
            np.add.at(v2, P[hit + 1], (w * kt)[hit + 1])
    e.append(v)
    e.append(v2)
    last_seen = np.full(n, -1.0)
    if len(P):
        last_seen[P] = np.arange(len(P))
    e.append(np.where(last_seen >= 0, np.exp(-(len(P) - 1 - last_seen) / 15.0), 0.0))
    v = np.zeros(n)
    v[c] = 1
    e.append(v)
    v = np.zeros(n)
    if len(pre) > 1 and pre[-2] != c:
        v[pre[-2]] = 1
    e.append(v)
    v = np.zeros(n)
    if pre[0] != c:
        v[pre[0]] = 1
    e.append(v)
    trip = np.zeros(n)
    trip[np.unique(pre)] = 1
    e.append(trip * (e[0] + 1e-3))
    e.append(trip * (e[1] + 1e-3))
    v, v2, v3 = np.zeros(n), np.zeros(n), np.zeros(n)
    if len(P) > 2 and len(pre) > 1:
        h2 = np.where((P[1:-1] == c) & (P[:-2] == pre[-2]))[0] + 1
        if len(h2):
            np.add.at(v, P[h2 + 1], w[h2 + 1])
    if len(P) > 1:
        hit = np.where(P[:-1] == c)[0]
        if len(hit):
            v2[P[hit[-1] + 1]] = 1.0
            np.add.at(v3, P[hit + 1], np.exp(-(len(P) - 1 - hit) / 20.0))
    e.append(v)
    e.append(v2)
    e.append(v3)
    e.append(np.ones(n))

    E = np.array(e)
    s = E.sum(1, keepdims=True)
    E /= np.where(s > 0, s, 1)
    gate = (min(2, int(np.log10(max(st.n_hist.get(u, 1), 1)))),
            int(len(st.user_next.get((u, c), {})) > 0),
            int(len(pre) > 2),
            gap_bin)
    return E, d, gate
