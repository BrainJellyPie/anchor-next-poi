"""Build the TKY split used by STHGCN, LLM4POI and GA-LLM (written as TKY† in the paper).

The steps follow the STHGCN preprocessing of the raw Foursquare TKY file:
frequency filter, chronological 80/10/10 split, removal of isolated check-ins,
24-hour sessions, last check-in of each validation/test session as the sample,
and removal of samples whose user or place does not occur in training.

The output uses the column layout of the GETNext CSV files, so the rest of the
code reads it like the other cities:

    python scripts/prepare_tky_sthgcn.py dataset_TSMC2014_TKY.txt data/TKY-S
"""
import argparse
import os

import numpy as np
import pandas as pd

COLUMNS = ["UserId", "PoiId", "PoiCategoryId", "PoiCategoryName",
           "Latitude", "Longitude", "TimezoneOffset", "UTCTime"]
DAY = 86400.0


def load_raw(path):
    df = pd.read_csv(path, sep="\t", encoding="latin-1", header=None, names=COLUMNS)
    df["UTCTime"] = pd.to_datetime(df["UTCTime"], format="%a %b %d %H:%M:%S +0000 %Y")
    df["LocalTime"] = df["UTCTime"] + pd.to_timedelta(df["TimezoneOffset"], unit="m")
    return df


def frequency_filter(df, min_poi=10, min_user=10):
    poi_n = df.groupby("PoiId")["UserId"].transform("size")
    df = df[poi_n >= min_poi]
    user_n = df.groupby("UserId")["PoiId"].transform("size")
    return df[user_n >= min_user]


def chronological_split(df):
    df = df.sort_values(["UserId", "LocalTime"], kind="stable").reset_index(drop=True)
    order = np.argsort(df["LocalTime"].values, kind="stable")
    n = len(df)
    tag = np.empty(n, dtype=object)
    tag[order[: int(n * 0.8)]] = "train"
    tag[order[int(n * 0.8): int(n * 0.9)]] = "validation"
    tag[order[int(n * 0.9):]] = "test"
    df["SplitTag"] = tag
    return df


def drop_isolated(df):
    """Remove check-ins that are more than 24 hours away from both neighbors of the same user."""
    t = df["LocalTime"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    u = df["UserId"].values
    prev_gap = np.r_[np.nan, np.diff(t)]
    next_gap = np.r_[np.diff(t), np.nan]
    same_prev = np.r_[False, u[1:] == u[:-1]]
    same_next = np.r_[u[:-1] == u[1:], False]
    far_prev = np.nan_to_num(prev_gap, nan=0.0) > DAY
    far_next = np.nan_to_num(next_gap, nan=0.0) > DAY
    isolated = (far_prev & far_next & same_prev & same_next)
    isolated |= far_next & same_next & ~same_prev
    isolated |= far_prev & same_prev & ~same_next
    return df[~isolated].reset_index(drop=True)


def sessions(df, max_gap_minutes=1440):
    df = df.sort_values(["UserId", "LocalTime"], kind="stable").reset_index(drop=True)
    gap = df["LocalTime"].diff().dt.total_seconds().values / 60.0
    new_user = np.r_[True, df["UserId"].values[1:] != df["UserId"].values[:-1]]
    new_session = new_user | (np.nan_to_num(gap, nan=0.0) > max_gap_minutes)
    df["trajectory_id"] = np.cumsum(new_session) - 1
    g = df.groupby("trajectory_id")
    df["traj_rank"] = g.cumcount() + 1
    df["traj_len"] = g["UserId"].transform("size")
    return df


def sample_tags(df):
    """Tag each check-in as a train, validation or test sample, or ignore it."""
    tag = df["SplitTag"].values.copy()
    tag[df["traj_rank"].values == 1] = "ignore"
    last = df["traj_rank"].values == df["traj_len"].values
    tag[np.isin(tag, ["validation", "test"]) & ~last] = "ignore"
    df["SampleTag"] = tag
    train = df[df["SampleTag"] == "train"]
    seen = df["UserId"].isin(set(train["UserId"])) & df["PoiId"].isin(set(train["PoiId"]))
    df.loc[df["SampleTag"].isin(["validation", "test"]) & ~seen, "SampleTag"] = "unseen"
    return df


def to_getnext_layout(df):
    lt = df["LocalTime"]
    out = pd.DataFrame({
        "user_id": df["UserId"].values,
        "POI_id": df["PoiId"].values,
        "POI_catid": df["PoiCategoryId"].values,
        "POI_catid_code": pd.factorize(df["PoiCategoryId"])[0],
        "POI_catname": df["PoiCategoryName"].values,
        "latitude": df["Latitude"].values,
        "longitude": df["Longitude"].values,
        "timezone": df["TimezoneOffset"].values,
        "UTC_time": df["UTCTime"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00").values,
        "local_time": lt.dt.strftime("%Y-%m-%d %H:%M:%S").values,
        "day_of_week": lt.dt.dayofweek.values,
        "norm_in_day_time": ((lt.dt.hour * 3600 + lt.dt.minute * 60 + lt.dt.second) / DAY).values,
        "trajectory_id": df["UserId"].astype(str).values + "_" + df["trajectory_id"].astype(str).values,
    })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="dataset_TSMC2014_TKY.txt")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    df = load_raw(args.raw)
    df = frequency_filter(df)
    df = chronological_split(df)
    df = drop_isolated(df)
    df = sessions(df)
    df = sample_tags(df)

    counts = df["SampleTag"].value_counts()
    print(f"check-ins {len(df):,}  trajectories {df['trajectory_id'].nunique():,}")
    print(f"samples  train {counts.get('train', 0):,}  validation {counts.get('validation', 0):,}  "
          f"test {counts.get('test', 0):,}")

    flat = to_getnext_layout(df)
    os.makedirs(args.out_dir, exist_ok=True)
    # Statistics use every check-in of the training period.
    flat[df["SplitTag"].values == "train"].to_csv(os.path.join(args.out_dir, "TKY_train.csv"), index=False)
    # A validation or test instance is the whole session that ends in a kept sample.
    for split, name in (("validation", "val"), ("test", "test")):
        traj = df.loc[df["SampleTag"] == split, "trajectory_id"].unique()
        keep = df["trajectory_id"].isin(traj).values
        flat[keep].to_csv(os.path.join(args.out_dir, f"TKY_{name}.csv"), index=False)


if __name__ == "__main__":
    main()
