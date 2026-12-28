"""Window between evaporation and decomposition (docs/physics_filter_ideas.md, item 17): first step, measured temperatures only

A molecule fails if it needs more heat to evaporate than it survives. margin = T_dec - T_vap, both measured, from the matched series
(database/external/literature_matched_series_eval.json): failed and working compounds of the same paper.

Rules fixed before the papers were read for temperatures (2026-12-29):
  T_vap   the first of these that the paper gives for both compounds of a pair: temperature at 1 Torr from a measured vapor pressure;
          TGA temperature at 50 % mass loss; TGA onset of mass loss
  T_dec   likewise: decomposition apart from the TGA (DSC, sealed tube, heating in solution, deposition without co-reactant);
          then a decomposition step in the TGA, reported separately, because the outcome often rests on the residue of the same TGA
  limits  "no decomposition up to T" is a lower limit; a pair counts only if the limit decides its order
  outcome as verified before (outcome_verified); "cond", "insufficient" and withdrawn labels are left out
  values  text or table of the paper; a value read from a figure is marked so. Nothing is estimated for a compound without a value
Compounds of the held-out set (literature_holdout_set.json) are not used.

Criterion fixed at the same time, over the pairs of a failed and a working compound of one series:
  0  at least 10 decided pairs from at least 3 series; otherwise there is no verdict
  1  the failed compound has the smaller margin in at least 75 % of the pairs
  2  that share is higher than for T_dec alone (lower in the failed one) and for T_vap alone (higher in the failed one), same pairs

    python scripts/benchmark/run_volatility_window.py   # stored values only
"""
import json
import os
from itertools import product

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "database", "external")
VAP, DEC = ("1 torr", "t50", "onset"), ("apart", "tga")
MIN_PAIRS, MIN_SERIES, MIN_SHARE = 10, 3, 0.75


def interval(q):
    """(lowest, highest) possible value of a measured temperature."""
    return (-float("inf") if q.get("limit") == "<" else q["c"], float("inf") if q.get("limit") == ">" else q["c"])


def smaller(a, b):
    """True or False if interval a lies below or above interval b, None if they overlap."""
    return True if a[1] < b[0] else False if a[0] > b[1] else None


def common(a, b, kinds):
    """The value of a and of b for the first kind that both have."""
    for k in kinds:
        found = [next((q for q in x if q["kind"] == k), None) for x in (a, b)]
        if all(found):
            return k, *map(interval, found)
    return None


def compare(fail, work):
    """Whether the failed compound has the smaller margin, the lower T_dec and the higher T_vap; None if no common kind of value."""
    v, d = common(fail["t_vap"], work["t_vap"], VAP), common(fail["t_dec"], work["t_dec"], DEC)
    if not v or not d:
        return None
    margin = [(dec[0] - vap[1], dec[1] - vap[0]) for vap, dec in ((v[1], d[1]), (v[2], d[2]))]
    return {"kinds": (v[0], d[0]), "margin": smaller(*margin), "t_dec": smaller(d[1], d[2]), "t_vap": smaller(v[2], v[1])}


def main():
    def read(name):
        with open(os.path.join(DATA, name), encoding="utf-8") as fh:
            return json.load(fh)["records"]

    values = {(r["series"], r["name"]): r for r in read("volatility_window.json")}
    outcome = {(r["series"], r["name"]): r["outcome_verified"] for r in read("literature_matched_series_eval.json")}
    pairs, total = [], 0
    for f, w in product(outcome, outcome):
        if f[0] != w[0] or (outcome[f], outcome[w]) != ("fail", "work"):
            continue
        total += 1
        c = compare(values[f], values[w]) if f in values and w in values else None
        if c:
            pairs.append({"series": f[0], "fail": f[1], "work": w[1], **c})
            print(pairs[-1])
    for o in ("fail", "work"):
        rows = [values.get(k, {"t_vap": [], "t_dec": []}) for k in outcome if outcome[k] == o]
        print(o, len(rows), "compounds; with T_vap", sum(bool(r["t_vap"]) for r in rows), "with a T_dec that is no limit",
              sum(any("limit" not in q for q in r["t_dec"]) for r in rows), "with both", sum(bool(r["t_vap"]) and any("limit" not in q for q in r["t_dec"]) for r in rows))
    decided = [p for p in pairs if p["margin"] is not None]
    print(f"pairs {total}, with both temperatures {len(pairs)}, decided {len(decided)}")
    if len(decided) < MIN_PAIRS or len({p["series"] for p in decided}) < MIN_SERIES:
        print(f"no verdict: fewer than {MIN_PAIRS} decided pairs or {MIN_SERIES} series")
        return
    share = {k: sum(p[k] is True for p in decided) / len(decided) for k in ("margin", "t_dec", "t_vap")}
    print(share, "passed:", share["margin"] >= MIN_SHARE and share["margin"] > max(share["t_dec"], share["t_vap"]))


if __name__ == "__main__":
    main()
