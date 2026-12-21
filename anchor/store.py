"""File layout of the outputs written by the scripts.

<out>/<city>/scores_<split>.npy                       mixture probabilities, one row per query
<out>/<city>/{personal,collective}_<split>.npy         rankings by the two expert groups
<out>/<city>/llm/<backbone>/<split>_<variant>.jsonl    LLM answers, one line per query
<out>/<city>/fused/<name>_<split>.jsonl                fused rankings
<out>/fusion/<name>.json                               fusion weights
"""
import json
import os

import numpy as np


def scores(out, city, split):
    return np.load(os.path.join(out, city, f"scores_{split}.npy"), mmap_mode="r")


def ranking_lists(out, city, split, kind):
    return np.load(os.path.join(out, city, f"{kind}_{split}.npy"), mmap_mode="r")


def llm_file(out, city, backbone, split, variant):
    return os.path.join(out, city, "llm", backbone, f"{split}_{variant}.jsonl")


def fused_file(out, city, name, split):
    return os.path.join(out, city, "fused", f"{name}_{split}.jsonl")


def read_jsonl(path):
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["query"]] = r
    return rows


def read_rankings(path):
    """Map query index -> ranked list of place indices."""
    return {q: r["ranking"] for q, r in read_jsonl(path).items()}
