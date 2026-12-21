"""Prompt templates.

Places are referred to by their integer index in the training data, not by the
original dataset identifiers.  Every prompt asks for ten place ids and is
answered in the form "Prediction: [id1, ..., id10]".

Prompt variants
  free                   history, current trip and target time (LLM-Mob style)
  anchored               free prompt plus the ranked anchor list with evidence
  anchored-shuffled      anchor list in random order, ranks hidden
  anchored-no-evidence   anchor list with ranks only
  anchored-no-trust      anchor list without the sentence on trusting the ranking
  hints                  free prompt plus unordered mixture candidates with evidence
  hints-ordered          hints in mixture order, ranks hidden
  hints-ranked           hints in mixture order with their ranks
  hints-no-evidence      hints without evidence
  hints-personal         hints from the personal experts only
  hints-collective       hints from the collective experts only
  nearest                the places nearest to the current place (LLMMove style)
"""
import re

import numpy as np

VARIANTS = ("free", "anchored", "anchored-shuffled", "anchored-no-evidence", "anchored-no-trust",
            "hints", "hints-ordered", "hints-ranked", "hints-no-evidence", "hints-personal", "hints-collective", "nearest")
DEFAULT_SIZE = {"anchored": 20, "hints": 12, "nearest": 20}

HEADER = ("Your task is to predict a user's next location (point of interest) from the activity pattern.\n"
          "<history> lists this user's past check-ins and <context> lists the check-ins of the current trip, "
          "both in chronological order, each as (local time, place id, category).\n")
ANSWER = "Answer with only: Prediction: [id1, id2, ..., id10]"
TRUST = "The statistical model is usually right; deviate only with a clear reason. "


def _checkin(data, place, time):
    return f"({time}, id {place}, {data.category_name[place]})"


def _base(data, inst, n_history):
    hist = "; ".join(_checkin(data, p, t) for p, t in data.recent_history(inst.user, n_history))
    trip = "; ".join(_checkin(data, int(p), t) for p, t in zip(inst.prefix, inst.prefix_times))
    return HEADER + f"<history>: {hist}\n<context>: {trip}\n<target time>: {inst.target_time}\n"


def _evidence(data, place, dist, visits):
    return f"{data.category_name[place]} | {dist[place]:.1f} km from current place | visited {int(visits[place])} times before"


def _shuffled(places, seed):
    rng = np.random.default_rng(seed)
    return [places[i] for i in rng.permutation(len(places))]


def build_prompt(variant, data, inst, ranking, key=0, size=None, personal=None, collective=None, n_history=40):
    """Return the prompt text.

    ranking     places ordered by the mixture, best first
    key         integer that seeds the random order of shuffled variants
    personal    ranking by the personal experts (for hints-personal)
    collective  ranking by the collective experts (for hints-collective)
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}")
    text = _base(data, inst, n_history)
    if variant == "free":
        return (text + "Consider the user's recurring places and times, and the recent context. "
                "Give the 10 most probable place ids for the next check-in, most probable first.\n" + ANSWER)

    family = variant.split("-")[0]
    k = size or DEFAULT_SIZE[family]
    current = int(inst.prefix[-1])
    dist = data.distance_km(current)
    visits = data.visit_counts(inst.user)

    if family == "anchored":
        places = [int(p) for p in ranking[:k]]
        if variant == "anchored-shuffled":
            lines = [f"id {p} | {_evidence(data, p, dist, visits)}" for p in _shuffled(places, key)]
            head = "<candidates> proposed by a statistical model (unordered):\n"
        elif variant == "anchored-no-evidence":
            lines = [f"id {p} | model rank {j + 1}" for j, p in enumerate(places)]
            head = "<candidates> proposed by a statistical model, best first:\n"
        else:
            lines = [f"id {p} | {_evidence(data, p, dist, visits)} | model rank {j + 1}" for j, p in enumerate(places)]
            head = "<candidates> proposed by a statistical model, best first:\n"
        trust = "" if variant == "anchored-no-trust" else TRUST
        return (text + head + "\n".join(lines) + "\n"
                "Using the user's habits (place, time of day, weekday), the trip context, distances and common sense "
                "about categories, re-order the candidates. " + trust +
                "Give the 10 most probable place ids for the next check-in, most probable first.\n" + ANSWER)

    if family == "hints":
        source = {"hints-personal": personal, "hints-collective": collective}.get(variant, ranking)
        places = [int(p) for p in source[:k]]
        if variant not in ("hints-ordered", "hints-ranked"):
            places = _shuffled(places, key)
        if variant == "hints-no-evidence":
            items = [f"id {p}" for p in places]
        else:
            items = [f"id {p} ({data.category_name[p]}, {dist[p]:.1f} km away, {int(visits[p])} past visits)" for p in places]
        if variant == "hints-ranked":
            items = [f"{x[:-1]}, model rank {j + 1})" for j, x in enumerate(items)]
        return (text + "<statistics> places that this user's long-term habits and other users' movements from the "
                "current place make plausible (hints, may include places absent from <history>): " + "; ".join(items) + "\n"
                "Consider the user's recurring places and times, the recent context, and the hints. "
                "Give the 10 most probable place ids for the next check-in, most probable first.\n" + ANSWER)

    # nearest places, as in LLMMove
    order = np.argsort(dist, kind="stable")
    places = [int(p) for p in order if p != current][:k]
    lines = [f"id {p} | {_evidence(data, p, dist, visits)}" for p in places]
    return (text + "<candidates> places near the current place, nearest first:\n" + "\n".join(lines) + "\n"
            "Using the user's habits, the trip context, distances and common sense about categories, "
            "give the 10 most probable place ids for the next check-in, most probable first.\n" + ANSWER)


def parse_answer(text, n_places):
    """Place ids from the last "Prediction: [...]" in an answer, without duplicates."""
    found = re.findall(r"Prediction:\s*\[([^\]]*)\]", text or "")
    if not found:
        return []
    out = []
    for x in re.findall(r"\d+", found[-1]):
        p = int(x)
        if p < n_places and p not in out:
            out.append(p)
    return out
