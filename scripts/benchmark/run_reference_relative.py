"""Does the difference to a molecule in use judge better than the absolute value? (stored values, no GPU)

Matched series (literature_matched_series_eval.json): BDE_min and the simple Delta E_dimer of SevenNet, fail against work.
Subtracting one constant per metal cannot change the order inside a series, so the question is whether one threshold holds
over all metals: AUROC of fail against work pooled over the series, absolute and relative, on the same compounds.

Reference = median of the molecules in use with the same metal:
  A  precursors of the DB (same protocol), without the compounds of the series themselves; at least 3, else no verdict;
  B  the other working compounds of the same paper; at least 1. The best case: a tested relative is already known.

Criteria fixed before the run, for each reference set:
  (1) the relative AUROC of BDE_min or Delta E_dimer is at least 0.70 and at least 0.10 above the absolute one;
  (2) the rule "worse than every reference" (no fitted number), for BDE_min or Delta E_dimer, catches more failures than the
      present flags (BDE_min < 25 or Delta E_dimer < -25) on the same compounds, with no more false alarms.
Coverage (compounds with a reference) is reported with both.

    python scripts/benchmark/run_reference_relative.py
"""
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
from summarize_literature_matched_series import BDE_FLAG, DIMER_FLAG, PATH  # noqa: E402

MIN_REFS = {"A": 3, "B": 1}
FLAG = {"bde": BDE_FLAG, "dimer": DIMER_FLAG}


def auroc(fail, work):
    """Probability that a failure lies below a working compound (ties 0.5); lower is worse for both descriptors."""
    d = np.subtract.outer(np.asarray(work, float), np.asarray(fail, float))
    return float(((d > 1e-9) + 0.5 * (np.abs(d) <= 1e-9)).mean())


def score(rows, refs_of, key, min_refs):
    """rows with >= min_refs references: AUROC absolute and relative, flags of the threshold and of the rule."""
    out = []
    for r in rows:
        refs = refs_of(r, key)
        if r[key] is not None and len(refs) >= min_refs:
            out.append({**r, "rel": r[key] - float(np.median(refs)), "flag": r[key] < FLAG[key], "rule": r[key] < min(refs)})
    fail, work = ([r for r in out if r["outcome"] == o] for o in ("fail", "work"))
    if not fail or not work:
        return None
    return {"n_fail": len(fail), "n_work": len(work), "metals": sorted({r["metal"] for r in out}),
            "auroc_abs": auroc([r[key] for r in fail], [r[key] for r in work]),
            "auroc_rel": auroc([r["rel"] for r in fail], [r["rel"] for r in work]),
            "flag": [sum(r["flag"] for r in fail), sum(r["flag"] for r in work)],
            "rule": [sum(r["rule"] for r in fail), sum(r["rule"] for r in work)], "rows": out}


def _identity(smiles):
    from rdkit import Chem

    from element_physics import close_kappa1_chelates, find_central_atom_intrinsic

    mol = Chem.MolFromSmiles(close_kappa1_chelates(smiles))
    return mol.GetAtomWithIdx(find_central_atom_intrinsic(mol)[0]).GetSymbol(), Chem.MolToSmiles(mol)


def load():
    """(series rows, DB references per metal) without held structures; a dimer hold concerns MACE-OMol or ORB, not these values."""
    from run_umlip_ensemble_198 import _combined_records

    rows = []
    with open(PATH, encoding="utf-8") as fh:
        for r in json.load(fh)["records"]:
            metal, smi = _identity(r.get("geometry_smiles") or r["smiles"])
            held = bool(r["hold_reasons"])
            rows.append({"name": r["name"], "series": r["series"], "metal": metal, "smiles": smi, "outcome": r["outcome_verified"],
                         "bde": None if held else r["bde_min_kcal_mol"], "dimer": None if held else r["delta_e_dimer_kcal_mol"]})
    series_smiles = {r["smiles"] for r in rows}
    with open(mlip.derived_path("benchmark_unified_latest_160.json"), encoding="utf-8") as fh:
        controls = {str(r["id"]) for r in json.load(fh)["records"] if r["label"] != 1}
    with open(mlip.derived_path("umlip_ensemble_198.json"), encoding="utf-8") as fh:
        hold = {k: r["hold_reasons"] for k, r in json.load(fh)["records"].items()}
    db = {}
    for r in _combined_records():
        metal, smi = _identity(r["smiles"])
        if r["id"] in controls or smi in series_smiles or any(h.startswith("structure") for h in hold[r["id"]]):
            continue
        db.setdefault(metal, []).append({"name": r["name"], "bde": r["sevenn_0"]["bde_min"], "dimer": r["sevenn_0"]["de_dimer"]})
    return rows, db


def main():
    rows, db = load()
    refs = {
        "A": lambda r, k: [x[k] for x in db.get(r["metal"], []) if x[k] is not None],
        "B": lambda r, k: [x[k] for x in rows if x["outcome"] == "work" and x["series"] == r["series"] and x["metal"] == r["metal"]
                           and x["name"] != r["name"] and x[k] is not None],
    }
    total = [sum(r["outcome"] == o and r["bde"] is not None for r in rows) for o in ("fail", "work")]
    print(f"failures {total[0]}, working {total[1]} (held structures left out)")
    for name, fn in refs.items():
        for key in ("bde", "dimer"):
            s = score(rows, fn, key, MIN_REFS[name])
            print(f"{name} {key:5s} covered fail {s['n_fail']}/{total[0]} work {s['n_work']}/{total[1]} {s['metals']}\n"
                  f"   AUROC absolute {s['auroc_abs']:.2f} relative {s['auroc_rel']:.2f} | caught, false alarms: "
                  f"flag {s['flag']}, worse than every reference {s['rule']}")
            print("   rule:", ", ".join(f"{r['name']} ({r['outcome']})" for r in s["rows"] if r["rule"] and r["outcome"] in ("fail", "work")))


if __name__ == "__main__":
    main()
