"""Filter v2: a verdict only where a calculated pathway agreed with the literature; everything else is held (stored values, no GPU).

Rules
  gate       the coordination gate of Track 1, unchanged. A reject is a warning.
  loss       the complex has a neutral ligand and the paper gives a vaporization temperature: a warning if T_loss
             (run_neutral_ligand_loss.py, 1 Torr, median of the three models, lowest over the ligands) lies below it.
             One temperature for the whole series, the highest the paper gives, so that it does not carry the outcome.
  reduction  only a comparison of two Cu or two Ag complexes with the same neutral ligand: the one that is easier to
             reduce to the metal in all three models (run_metal_reduction.py, reaction B) is the worse one.
  held       no rule applies, the structure is held (hold_reasons), or the models disagree on the reduction. Held is not a pass.
             BDE_min < 25 and Delta E_dimer < -25 kcal/mol give no v2 warning: on the matched series they add no failure.

Two compounds of a series are compared by the loss rule if it warns about one and clears the other, else by the reduction rule.

Criterion for the held-out set, fixed before any of its values exist: over all fail/work pairs of a series, S = right - wrong
comparisons; passed if p < 0.05 for S under exact permutation of the outcomes within each series (one-sided). Passing supports
v2 inside its scope only. The matched series below are development data: both rules were found on them.
Result: not passed (S = -9, p = 0.88; run_holdout_v2.py, LOG.md 2026-12-27).
The loss rule is dropped: its energies failed against measured gas-phase values (run_ligand_loss_reference.py, DECISIONS.md 2026-12-27).
The code stays as the version that was tested.

    python scripts/benchmark/filter_v2.py
"""
import json
import os
import sys
from collections import defaultdict
from itertools import combinations

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
from summarize_literature_matched_series import PATH  # noqa: E402

REDUCTION_METALS = ("Cu", "Ag")


def loss_warning(r):
    """True (a neutral ligand is lost before the compound evaporates), False, or None if the rule does not apply."""
    if r["held"] or not r["t_loss_c"] or r["source_temp_c"] is None:
        return None
    return any(t is not None and t < r["source_temp_c"] for t in r["t_loss_c"].values())


def verdict(r):
    """("warning" or "held", reason)"""
    if r["gate_reasons"]:
        return "warning", "gate"
    warned = loss_warning(r)
    return ("warning", "loss") if warned else ("held", "no rule applies" if warned is None else "ligand stays, other pathways not judged")


def compare(a, b):
    """(1 if a is the worse one, -1 if b is, 0 if held; the rule)"""
    wa, wb = loss_warning(a), loss_warning(b)
    if None not in (wa, wb) and wa != wb:
        return (1 if wa else -1), "loss"
    if (a["metal"] == b["metal"] in REDUCTION_METALS and a["t_loss_c"] and a["t_loss_c"].keys() == b["t_loss_c"].keys()
            and a["reduction"] and b["reduction"] and not a["held"] and not b["held"]):
        diff = [a["reduction"][m] - b["reduction"][m] for m in a["reduction"]]
        if all(d < 0 for d in diff):
            return 1, "reduction"
        if all(d > 0 for d in diff):
            return -1, "reduction"
    return 0, "held"


def pairs(rows):
    """[(fail, work, sign, rule)] of every fail/work pair in a series."""
    return [(f, w, *compare(f, w)) for f in rows for w in rows
            if f["series"] == w["series"] and f["outcome"] == "fail" and w["outcome"] == "work"]


def permutation_p(rows):
    """(S, one-sided exact p) for S = right - wrong comparisons, outcomes permuted within each series."""
    observed, dist = 0, {0: 1.0}
    for series in sorted({r["series"] for r in rows}):
        group = [r for r in rows if r["series"] == series and r["outcome"] in ("fail", "work")]
        n = len(group)
        fails = [i for i, r in enumerate(group) if r["outcome"] == "fail"]
        sign = {(i, j): compare(group[i], group[j])[0] for i in range(n) for j in range(n) if i != j}
        if not any(sign.values()):
            continue  # adds 0 to every permutation

        def score(chosen):
            return sum(sign[i, j] for i in chosen for j in range(n) if j not in chosen)

        observed += score(fails)
        counts = defaultdict(int)
        for chosen in combinations(range(n), len(fails)):
            counts[score(chosen)] += 1
        total = sum(counts.values())
        new = defaultdict(float)
        for s, p in dist.items():
            for t, c in counts.items():
                new[s + t] += p * c / total
        dist = new
    return observed, sum(p for s, p in dist.items() if s >= observed)


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_series():
    """The matched series with the stored loss temperatures and reduction energies."""
    from run_reference_relative import _identity

    loss, temp = defaultdict(dict), {}
    for r in _read(mlip.derived_path("neutral_ligand_loss.json"))["records"]:
        if "series" in r:
            loss[r["name"]][r["ligand"]] = r["t_loss_median_c"]
            temp[r["name"]] = r.get("source_temp_c")
    reduction = {r["name"]: {m: v["B"] for m, v in r["relative_to_acac"].items()}
                 for r in _read(mlip.derived_path("metal_reduction.json"))["records"]}
    return [{"name": r["name"], "series": r["series"], "outcome": r["outcome_verified"], "gate_reasons": r["gate_reasons"],
             "metal": _identity(r.get("geometry_smiles") or r["smiles"])[0], "held": bool(r["hold_reasons"]),
             "t_loss_c": loss.get(r["name"], {}), "source_temp_c": temp.get(r["name"]), "reduction": reduction.get(r["name"])}
            for r in _read(PATH)["records"]]


def database_loss():
    """{DB id: (name, lowest T_loss)}: precursors in use, so a warning at their source temperature would be a false alarm."""
    out = {}
    for r in _read(mlip.derived_path("neutral_ligand_loss.json"))["records"]:
        if "series" not in r and r["t_loss_median_c"] < out.get(r["id"], (None, float("inf")))[1]:
            out[r["id"]] = (r["name"], r["t_loss_median_c"])
    return out


def main():
    rows = [r for r in load_series() if not r["held"]]
    for outcome in ("fail", "work"):
        group = [r for r in rows if r["outcome"] == outcome]
        warned = [(r["name"], verdict(r)[1]) for r in group if verdict(r)[0] == "warning"]
        in_scope = sum(loss_warning(r) is not None for r in group)
        print(f"{outcome}: warned {len(warned)} of {len(group)} (loss rule applies to {in_scope})", warned)
    result = pairs(rows)
    print(f"\nfail/work pairs: {len(result)}")
    for rule in ("loss", "reduction"):
        signs = [s for _, _, s, used in result if used == rule]
        print(f"  {rule:9s} right {signs.count(1)}, wrong {signs.count(-1)}")
    print(f"  held      {sum(s == 0 for _, _, s, _ in result)}")
    print("  S = {}, p = {:.4f} (development data)".format(*permutation_p(rows)))
    db = database_loss()
    low = sorted((t, i, name) for i, (name, t) in db.items() if t < 25.0)
    print(f"\nDB precursors with a neutral ligand: {len(db)}; T_loss below 25 C although in use: {len(low)}")
    for t, i, name in low:
        print(f"  {t:5.0f} C  {i} {name}")


if __name__ == "__main__":
    main()
