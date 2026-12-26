#!/usr/bin/env python3
"""Convergence of the relaxed monomer energy with the force criterion fmax.

Each precursor is relaxed once with LBFGS from the start geometry of its feature record down to the tightest fmax.
LBFGS uses fmax only to stop, so the first step that meets a looser fmax is the structure a run with that fmax returns.
Energies are given relative to the tightest point of the same run.

Sample: N_SAMPLE precursors (no inhibitors or controls, at least MIN_ATOMS atoms), evenly spaced in atom count.

    python scripts/benchmark/run_fmax_convergence.py
Output: database/mlip/<tag>/derived/fmax_convergence.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.optimize import LBFGS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
from run_phase2_sevenn_features import MONO_RELAX, relax_start_geometry, start_geometry_hash  # noqa: E402

OUT_PATH = mlip.derived_path("fmax_convergence.json")
FMAX_LEVELS = [0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.002]  # units: eV/A
MAX_STEPS = 1500
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
N_SAMPLE = 30
MIN_ATOMS = 5
EV_TO_KCAL = 23.060548

_CALC = None


def _read(name):
    with open(mlip.data_path(name), encoding="utf-8") as fh:
        return json.load(fh)


def sample():
    """N_SAMPLE feature records with their start geometry, evenly spaced in atom count."""
    pool = {}
    for name in ("features_phase2_55.json", "features_expanded_elements_75.json", "features_patent_expansion_49.json",
                 "features_db_backfill_74.json"):
        data = _read(name)
        for r in data.get("features") or data["records"]:
            if (r.get("target_type") or "precursor").lower() == "precursor":
                pool[r["id"]] = r
    for r in _read("hapto_dative_sevenn.json")["records"]:  # overrides the eta1 records
        if r["id"] in pool:
            pool[r["id"]] = r
    recs = sorted((r for r in pool.values() if len(r["relaxed_geoms"]["mono"]["symbols"]) >= MIN_ATOMS),
                  key=lambda r: (len(r["relaxed_geoms"]["mono"]["symbols"]), r["id"]))
    return [recs[i] for i in np.linspace(0, len(recs) - 1, N_SAMPLE).round().astype(int)]


def _init_worker():
    global _CALC
    torch.cuda.set_per_process_memory_fraction(0.6 / WORKERS)  # a full GPU spills to host memory on Windows (CLAUDE.md)
    _CALC = mlip.make_calculator()


def converge(rec):
    """Energy, step and RMSD at the first step that meets each fmax level."""
    torch.cuda.empty_cache()
    t0 = time.time()
    mol, pos = relax_start_geometry(rec["relax_smiles"])
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    if start_geometry_hash(symbols, pos) != rec["start_hash"]:
        raise ValueError(f"{rec['id']}: start geometry differs from the stored record")
    atoms = Atoms(symbols, positions=pos - pos.mean(axis=0), cell=[50.0] * 3, pbc=False, calculator=_CALC)
    opt = LBFGS(atoms, logfile=None)
    hits = {}
    for _ in opt.irun(fmax=FMAX_LEVELS[-1], steps=MAX_STEPS):
        fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        for level in FMAX_LEVELS:
            if level not in hits and fmax <= level:
                hits[level] = (float(atoms.get_potential_energy()), opt.nsteps, atoms.get_positions())
    e_ref = float(atoms.get_potential_energy())
    ref = atoms.copy()
    levels = {}
    for level, (e, step, p) in hits.items():
        at = Atoms(symbols, positions=p)
        minimize_rotation_and_translation(ref, at)
        levels[str(level)] = {"step": step, "de_kcal_mol": round((e - e_ref) * EV_TO_KCAL, 4),
                              "rmsd_ang": round(float(np.sqrt(((at.positions - ref.positions) ** 2).sum(1).mean())), 4)}
    e_stored = rec["relaxed_geoms"]["mono"]["e_ev"]
    e_prod = hits[MONO_RELAX["fmax"]][0] if MONO_RELAX["fmax"] in hits else None
    return {"id": rec["id"], "name": rec["name"], "smiles": rec["relax_smiles"], "center_atom": rec["center_atom"],
            "n_atoms": len(symbols), "e_ref_ev": e_ref, "ref_fmax_ev_ang": round(fmax, 5), "ref_steps": opt.nsteps,
            "stored_minus_rerun_kcal_mol": None if e_prod is None else round((e_stored - e_prod) * EV_TO_KCAL, 3),
            "levels": levels, "elapsed_s": round(time.time() - t0, 1)}


def summarize(records):
    """Statistics per fmax level, without runs that ended in another minimum than the feature record: this script has no
    retry for a lost ligand (``relax_bound_monomer``), so AuCl(PF3) loses its PF3 here."""
    records = [r for r in records if abs(r["stored_minus_rerun_kcal_mol"]) < 1.0]
    out = {}
    for level in map(str, FMAX_LEVELS):
        hit = [r["levels"][level] for r in records if level in r["levels"]]
        de = np.array([h["de_kcal_mol"] for h in hit])
        steps = [h["step"] for h in hit]
        out[level] = {"n": len(hit), "de_median": round(float(np.median(de)), 3),
                      "de_p90": round(float(np.percentile(de, 90)), 3), "de_max": round(float(de.max()), 3),
                      "steps_median": float(np.median(steps)), "steps_max": int(max(steps)),
                      "rmsd_median": round(float(np.median([h["rmsd_ang"] for h in hit])), 3)}
    return out


def main():
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    recs = sample()
    done = {}
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool:
        futures = [pool.submit(converge, r) for r in reversed(recs)]  # large molecules first
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            done[r["id"]] = r
            print(f"[{i:02d}/{N_SAMPLE}] {r['id']} {r['name'][:24]} n={r['n_atoms']} steps={r['ref_steps']} "
                  f"fmax={r['ref_fmax_ev_ang']} stored-rerun={r['stored_minus_rerun_kcal_mol']} {r['elapsed_s']}s | "
                  + " ".join(f"{k}:{v['de_kcal_mol']:.2f}" for k, v in r["levels"].items()))
    records = [done[r["id"]] for r in recs]
    summary = summarize(records)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"script": "scripts/benchmark/run_fmax_convergence.py", "mlip": mlip.ACTIVE,
                                "optimizer": "LBFGS", "max_steps": MAX_STEPS, "fmax_levels_ev_ang": FMAX_LEVELS,
                                "production_fmax_ev_ang": MONO_RELAX["fmax"]},
                   "summary": summary, "records": records}, fh, indent=1, ensure_ascii=False)
    for level, s in summary.items():
        print(level, s)


if __name__ == "__main__":
    main()
