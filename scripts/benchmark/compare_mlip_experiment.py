"""Compare the three ensemble MLIPs with each other and with experiment, from stored values only (no MLIP run).

    python scripts/benchmark/compare_mlip_experiment.py

1. Pairwise differences of BDE_min, E_coh and Delta E_dimer over the ensemble molecules. "Odd one out" is the
   model outside the closest pair.
2. Bond enthalpies at 298 K against database/external/experimental_bde_reference.json:
   D298(model) = Delta E(model, single points on the SevenNet-relaxed geometries) + corr_kcal of that file (RRHO
   zero-point and thermal part, minus the atomic spin-orbit energy). Set "main" is summarized; set "uncertain"
   is only listed. A record whose geometry changed since corr_kcal was computed is skipped.
3. Spearman rank correlation of BDE_min with the curated decomposition temperatures (range midpoints).

MACE-OMol and ORB-v3-omol are trained on the same data (OMol25), so their agreement is not independent evidence.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

import mlip

EXTERNAL = os.path.join(mlip.PROJECT_ROOT, "database", "external")
MODELS = (mlip.label(), "MACE-OMol", "ORB-v3-omol")
SHORT = ("7net", "MACE", "ORB")
EV_TO_KCAL = 23.0605


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def model_values(ensemble, key):
    """(n, 3) array of one metric for the molecules where every model has a value."""
    rows = [[r["per_model_metrics"].get(m, {}).get(key) for m in MODELS] for r in ensemble.values()]
    return np.array([v for v in rows if None not in v])


def print_model_differences(ensemble):
    for key in ("bde_min", "e_coh", "de_dimer"):
        a = model_values(ensemble, key)
        print(f"{key}: n={len(a)}")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            print(f"  {SHORT[j]:4s} - {SHORT[i]:4s} median {np.median(a[:, j] - a[:, i]):7.2f}  "
                  f"Spearman {spearmanr(a[:, i], a[:, j])[0]:.3f}")
        gaps = np.array([abs(a[:, 1] - a[:, 2]), abs(a[:, 0] - a[:, 2]), abs(a[:, 0] - a[:, 1])]).T
        odd = np.bincount(gaps.argmin(1), minlength=3)
        print("  odd one out", ", ".join(f"{s} {n} ({n / len(a):.0%})" for s, n in zip(SHORT, odd)))


def bond_energies(ref, relaxed, mace, orb):
    """Delta E (kcal/mol) of the cut per model, or None when a geometry is not the one of corr_kcal."""
    rid, cut = ref["id"], ref["cut"]
    if {relaxed[rid]["geom_hash"], mace[rid]["geom_hash"], orb[rid]["geom_hash"]} != {ref["geom_hash"]}:
        return None
    geoms = relaxed[rid]["relaxed_geoms"]
    sevenn = (sum(f["e_ev"] for f in geoms["cuts"][cut]["frags"]) - geoms["mono"]["e_ev"]) * EV_TO_KCAL
    return np.array([sevenn, mace[rid]["models"]["MACE-OMol"]["cut_bdes"][cut],
                     orb[rid]["models"]["ORB-v3-omol"]["cut_bdes"][cut]])


def print_bond_errors(refs):
    relaxed = load(mlip.derived_path("ensemble_relaxed_198.json"))["records"]
    mace = load(mlip.derived_path("ensemble_bde_v2_mace.json"))["records"]
    orb = load(mlip.derived_path("ensemble_bde_v2_orb.json"))["records"]
    main = []
    print(f"\nD298 (kcal/mol)\n{'bond':28s} {'exp':>6s}   " + " ".join(f"{s:>6s}" for s in SHORT) + "   errors")
    for ref in refs:
        de = bond_energies(ref, relaxed, mace, orb)
        if de is None:
            print(f"{ref['bond']:28s} skipped: geometry changed, corr_kcal must be recomputed")
            continue
        d298 = de + ref["corr_kcal"]
        err = d298 - ref["exp_kcal"]
        mark = "" if ref["set"] == "main" else "  (uncertain)"
        print(f"{ref['bond']:28s} {ref['exp_kcal']:6.1f}   " + " ".join(f"{v:6.1f}" for v in d298)
              + "   " + " ".join(f"{e:+6.1f}" for e in err) + mark)
        if ref["set"] == "main":
            main.append((ref["group"], err))
    groups = list(dict.fromkeys(g for g, _ in main))
    for name in groups + ["all"]:
        e = np.array([err for g, err in main if name in (g, "all")])
        closest = np.bincount(abs(e).argmin(1), minlength=3)
        print(f"{name:22s} n={len(e):2d}  MAE " + " ".join(f"{v:5.1f}" for v in abs(e).mean(0))
              + "   mean error " + " ".join(f"{v:+5.1f}" for v in e.mean(0)) + f"   closest {closest.tolist()}")


def print_tdec_correlation(ensemble):
    records = load(os.path.join(EXTERNAL, "thermal_decomposition_db.json"))["records"]
    rows = []
    for rid, r in records.items():
        if rid in ensemble:
            bde = [ensemble[rid]["per_model_metrics"].get(m, {}).get("bde_min") for m in MODELS]
            if None not in bde:
                rows.append(bde + [(r["t_dec_c_min"] + r["t_dec_c_max"]) / 2])
    a = np.array(rows)
    print(f"\nSpearman BDE_min vs T_dec (n={len(a)}): "
          + ", ".join(f"{s} {spearmanr(a[:, i], a[:, 3])[0]:.2f}" for i, s in enumerate(SHORT)))


def main():
    ensemble = load(mlip.derived_path("umlip_ensemble_198.json"))["records"]
    print_model_differences(ensemble)
    print_bond_errors(load(os.path.join(EXTERNAL, "experimental_bde_reference.json"))["records"])
    print_tdec_correlation(ensemble)
    return 0


if __name__ == "__main__":
    sys.exit(main())
