"""Check-in data in the CSV layout of the GETNext splits."""
import os
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

CITY_FILES = {
    "NYC": "NYC/NYC/NYC_{}.csv",
    "TKY": "TKY/TKY_{}.csv",
    "CA": "Gowalla-CA/gowalla_{}.csv",
    "TKY-S": "TKY-S/TKY_{}.csv",  # STHGCN preprocessing, see scripts/prepare_tky_sthgcn.py
}
SPLITS = ("train", "val", "test")
# Shortest trajectory that forms a query. The GETNext splits are evaluated on
# trajectories with at least three check-ins, and STHGCN evaluates every
# session with at least two.
MIN_LENGTH = {"NYC": 3, "TKY": 3, "CA": 3, "TKY-S": 2}
EARTH_RADIUS_KM = 6371.0


class Instance(NamedTuple):
    """One prediction: the next place after a trip prefix of one user."""
    user: str
    prefix: np.ndarray      # place indices of the current trip, last one is the current place
    target: int
    tod: float              # time of day of the current check-in, in [0, 1)
    dow: int
    ts: int                 # unix time of the current check-in
    target_tod: float       # the same three fields for the target check-in
    target_dow: int
    target_ts: int
    prefix_times: tuple     # local time strings of the prefix check-ins
    target_time: str


def _category_name(raw):
    # Gowalla stores categories as "[{'url': ...; 'name': 'Coffee Shop'}]".
    m = re.findall(r"'name':\s*'([^']*)'", str(raw))
    return ", ".join(m) if m else str(raw)


def _read(path):
    d = pd.read_csv(path)
    tcol = "UTC_time" if "UTC_time" in d else "checkin_time"
    utc = pd.to_datetime(d[tcol], utc=True)
    d["ts"] = (utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
    if "local_time" in d:
        local = pd.to_datetime(d["local_time"].astype(str).str.slice(0, 19))
    else:  # Gowalla CA has UTC times only
        local = (utc - pd.Timedelta("8h")).dt.tz_localize(None)
    d["local"] = local.dt.strftime("%Y-%m-%d %H:%M %a")
    if "day_of_week" not in d:
        d["day_of_week"] = local.dt.dayofweek
    if "POI_catid_code" not in d:
        d["POI_catid_code"] = pd.factorize(d["POI_catname"])[0]
    d["user_id"] = d["user_id"].astype(str)
    return d.sort_values(["trajectory_id", "ts"], kind="stable")


class CityData:
    """Training check-ins, place metadata and prediction instances of one city.

    Places are indexed by their order of appearance in the training split, and
    check-ins at places that never occur in training are dropped.
    """

    def __init__(self, root, city):
        if city not in CITY_FILES:
            raise ValueError(f"unknown city {city!r}, expected one of {sorted(CITY_FILES)}")
        self.city = city
        frames = {s: _read(os.path.join(root, CITY_FILES[city].format(s))) for s in SPLITS}
        self.place_ids = pd.unique(frames["train"]["POI_id"])
        index = {p: i for i, p in enumerate(self.place_ids)}
        self.n_places = len(index)
        for s, d in frames.items():
            d = d[d["POI_id"].isin(index)].copy()
            d["p"] = d["POI_id"].map(index).astype(int)
            frames[s] = d
        self.frames = frames
        self.users = set(frames["train"]["user_id"])

        meta = frames["train"].drop_duplicates("p").set_index("p").sort_index()
        self.lat = np.radians(meta["latitude"].values.astype(float))
        self.lon = np.radians(meta["longitude"].values.astype(float))
        self.category = pd.factorize(meta["POI_catid_code"].values)[0]
        self.n_categories = int(self.category.max()) + 1
        self.category_name = [_category_name(c) for c in meta["POI_catname"].values]

        train = frames["train"].sort_values("ts", kind="stable")
        self.history = {u: (g["p"].values, g["local"].values, g["ts"].values)
                        for u, g in train.groupby("user_id", sort=False)}
        self._instances = {}

    def instances(self, split):
        """Trajectories of users seen in training, with at least MIN_LENGTH check-ins.

        The last check-in is the target, and its time is part of the query.
        """
        if split not in self._instances:
            out = []
            for _, g in self.frames[split].groupby("trajectory_id", sort=False):
                u = g["user_id"].iloc[0]
                if u not in self.users or len(g) < MIN_LENGTH[self.city]:
                    continue
                p = g["p"].values
                tod = g["norm_in_day_time"].values.astype(float)
                dow = g["day_of_week"].values.astype(int)
                ts = g["ts"].values.astype(np.int64)
                loc = g["local"].values
                out.append(Instance(u, p[:-1], int(p[-1]), float(tod[-2]), int(dow[-2]), int(ts[-2]),
                                    float(tod[-1]), int(dow[-1]), int(ts[-1]), tuple(loc[:-1]), str(loc[-1])))
            self._instances[split] = out
        return self._instances[split]

    def distance_km(self, place):
        """Great-circle distance from one place to every place."""
        dlat, dlon = self.lat - self.lat[place], self.lon - self.lon[place]
        a = np.sin(dlat / 2) ** 2 + np.cos(self.lat[place]) * np.cos(self.lat) * np.sin(dlon / 2) ** 2
        return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    def visit_counts(self, user):
        p = self.history.get(user, (np.zeros(0, int),))[0]
        return np.bincount(p, minlength=self.n_places)

    def recent_history(self, user, n=40):
        """The last n training check-ins of a user as (place, local time) pairs."""
        p, t, _ = self.history[user]
        return list(zip(p[-n:].tolist(), t[-n:].tolist()))
