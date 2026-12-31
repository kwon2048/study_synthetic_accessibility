"""Loss of a neutral ligand: calculated against measured gas-phase enthalpies (database/external/gas_phase_ligand_loss.json).

Filter v2 judges this loss by T_loss (run_neutral_ligand_loss.py), and failed on the held-out set (DECISIONS.md 2026-12-27). T_loss had only
been compared with work/fail outcomes, so the energies themselves are tested here on 17 measured reactions, 13 to 46 kcal/mol.
Criterion, fixed before any energy was calculated (LOG.md 2026-12-27); both must hold for the median of the three models:

  1. size   mean absolute error of Delta H at the temperature of the measurement <= 3.0 kcal/mol, about 60 C in T_loss.
  2. order  at least 80 % of the close pairs in the right order. Close: the measured values differ by more than their combined
            uncertainty and by at most 10 kcal/mol; wider pairs are easy and would hide errors.

Passed: the energies are right for these classes. Failed: the loss rule has no basis and is dropped. The set has no beta-diketonate and
no Cu or Ag complex, so passing does not clear the Ag(hfac) adducts, where v2 failed.

Result: failed, 6.0 kcal/mol and 31 of 50 close pairs (62 %). The loss rule is dropped (DECISIONS.md 2026-12-27).

Protocol of the rule: 7net-omni geometries and harmonic frequencies, single points of MACE-OMol and ORB-v3-omol, lowest spin. Lowest of
several start geometries for the complex; the rest is relaxed after each equal ligand is removed in turn, the lowest counts. Reported
beside the criterion: each model, each family, T_loss, the four measured entropies, and triplet Fe(CO)4 and Fe(CO)3L (their ground state).

    python scripts/benchmark/run_ligand_loss_reference.py --mode relax                              # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_ligand_loss_reference.py --mode energies    # MACE-OMol, ORB
    python scripts/benchmark/run_ligand_loss_reference.py --mode score
Output: database/mlip/<tag>/derived/ligand_loss_reference.json
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
import run_neutral_ligand_loss as loss  # noqa: E402

DATA = os.path.join(mlip.PROJECT_ROOT, "database", "external", "gas_phase_ligand_loss.json")
GEOMS = mlip.data_path("_ligand_loss_reference_geoms_ckpt.jsonl")
ENERGIES = mlip.data_path("_ligand_loss_reference_energy_ckpt.jsonl")
OUT_PATH = mlip.derived_path("ligand_loss_reference.json")
SEEDS = range(1, 7)
MAX_MAE, MIN_ORDER, MAX_GAP = 3.0, 0.8, 10.0
WORKERS = loss.WORKERS


def _init_worker():
    loss._init_worker()


def _start(smiles, seed):
    """(mol, positions); pi ligands face-on."""
    from rdkit import Chem

    from element_physics import find_central_atom_intrinsic
    from hapticity import embed_hapto_3d
    from run_ligand_redistribution import _embed

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    pos = embed_hapto_3d(mol, find_central_atom_intrinsic(mol)[0], seed)
    if pos is None:
        emb = _embed(smiles, seed)
        pos = None if emb is None else emb[1]
    return mol, pos


def ligand_atoms(mol, ligand):
    """Atom indices (with H) of every ligand of the complex that has the formula of ``ligand``."""
    from rdkit import Chem

    from element_physics import find_central_atom_intrinsic

    formula = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(ligand)).GetAtoms())
    metal = find_central_atom_intrinsic(mol)[0]
    free = Chem.RWMol(mol)
    for n in [a.GetIdx() for a in mol.GetAtomWithIdx(metal).GetNeighbors()]:
        free.RemoveBond(metal, n)
    return [f for f in Chem.GetMolFrags(free) if metal not in f and Counter(mol.GetAtomWithIdx(i).GetSymbol() for i in f) == formula]


def _relax(syms, pos):
    from dimer_search_v2 import relax

    res = relax(syms, np.asarray(pos, dtype=float), loss._CALC, steps=800, fmax=0.01)
    return None if res is None else {"symbols": list(syms), "pos": np.round(res[1], 5).tolist(), "e_ev": float(res[0])}


def _reaction(rec):
    """Relaxed complex, rest and ligand with their frequencies."""
    from run_metal_reduction import bonds_kept

    best = None
    for seed in SEEDS:
        mol, pos = _start(rec["smiles"], seed)
        g = None if pos is None else _relax([a.GetSymbol() for a in mol.GetAtoms()], pos)
        if g and bonds_kept(mol, np.array(g["pos"])) and (best is None or g["e_ev"] < best["e_ev"]):
            best = g
    if best is None:
        return {"name": rec["name"], "geoms": None}
    rests, ligs = [], []
    for atoms in ligand_atoms(mol, rec["lost_ligand"]):
        keep = [i for i in range(mol.GetNumAtoms()) if i not in atoms]
        for out, idx in ((rests, keep), (ligs, atoms)):
            out.append(_relax([best["symbols"][i] for i in idx], [best["pos"][i] for i in idx]))
    geoms = [best, min(filter(None, rests), key=lambda g: g["e_ev"]), min(filter(None, ligs), key=lambda g: g["e_ev"])]
    return {"name": rec["name"], "smiles": rec["smiles"], "geoms": geoms, "freqs_cm": [loss._freq_one("", g)[1] for g in geoms]}


def _lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_relax():
    done = {o["name"] for o in _lines(GEOMS)}
    todo = [r for r in loss._read(DATA)["records"] if r["name"] not in done]
    if not todo:
        return
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool, open(GEOMS, "a", encoding="utf-8") as fh:
        for n, fut in enumerate(as_completed([pool.submit(_reaction, r) for r in todo]), start=1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"  {n}/{len(todo)} {res['name']} {'ok' if res['geoms'] else 'NO STRUCTURE'}", flush=True)


def run_energies():
    from ase import Atoms

    recs = [o for o in _lines(GEOMS) if o["geoms"]]
    out = {o["name"]: {} for o in recs}
    for model in loss.OMOL:
        calc = mlip.OmolSinglePoint(model)
        for o in recs:
            for label, spins in (("", (1, 1, 1)), (" triplet", (1, 3, 1))):
                if label and "Fe" not in o["geoms"][0]["symbols"]:
                    continue
                e = []
                for g, spin in zip(o["geoms"], spins):
                    at = Atoms(g["symbols"], positions=g["pos"])
                    assert at.get_atomic_numbers().sum() % 2 == 0
                    at.info.update(charge=0, spin=spin)
                    for c in calc._calcs.values():
                        c.reset()  # ASE returns the cached energy if only the spin changes
                    e.append(float(calc.get_potential_energy(at)))
                out[o["name"]][model + label] = e
    with open(ENERGIES, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"name": k, "e_ev": v}) + "\n" for k, v in out.items())


def criterion(rows, key):
    """Both parts for the values rows[i][key]; ``rows`` also hold the measured value and its uncertainty."""
    err = [r[key] - r["measured"] for r in rows]
    right = close = 0
    for a, b in combinations(rows, 2):
        gap = a["measured"] - b["measured"]
        if np.hypot(a["uncertainty"], b["uncertainty"]) < abs(gap) <= MAX_GAP:
            close += 1
            right += int(gap * (a[key] - b[key]) > 0)
    mae = float(np.mean(np.abs(err)))
    order = right / close if close else None
    return {"mae": round(mae, 2), "mean_error": round(float(np.mean(err)), 2), "close_pairs": close, "right_order": right,
            "right_share": None if order is None else round(order, 3), "passed": bool(mae <= MAX_MAE and order is not None and order >= MIN_ORDER)}


def run_score():
    geoms = {o["name"]: o for o in _lines(GEOMS)}
    energies = {o["name"]: o["e_ev"] for o in _lines(ENERGIES)}
    rows, triplet = [], []
    for rec in loss._read(DATA)["records"]:
        o = geoms[rec["name"]]
        if not o["geoms"]:
            print("no structure:", rec["name"])
            continue
        e = {mlip.label(): [g["e_ev"] for g in o["geoms"]], **energies[rec["name"]]}
        de = {m: (v[1] + v[2] - v[0]) * loss.EV_TO_KCAL for m, v in e.items()}
        dh_corr, ds = loss.reaction_terms(o["geoms"], o["freqs_cm"], rec["temp_k"])

        def terms(t):
            return loss.reaction_terms(o["geoms"], o["freqs_cm"], t)

        lowest = [mlip.label(), *loss.OMOL]
        row = {"name": rec["name"], "family": rec["family"], "measured": rec["delta_h_kcal_mol"], "uncertainty": rec["uncertainty_kcal_mol"],
               **{m: round(de[m] + dh_corr, 2) for m in lowest}, "median": round(float(np.median([de[m] for m in lowest])) + dh_corr, 2),
               "delta_s_calc_cal_mol_k": round(ds * 1000, 1), "delta_s_measured_cal_mol_k": rec["delta_s_cal_mol_k"],
               # measured Delta H with the calculated entropy and heat capacity
               "t_loss_c": loss.loss_temperature_c(float(np.median([de[m] for m in lowest])), terms),
               "t_loss_measured_c": loss.loss_temperature_c(rec["delta_h_kcal_mol"] - dh_corr, terms),
               "lowest_freqs_cm": [f[0] for f in o["freqs_cm"]]}
        rows.append(row)
        three = [de[mlip.label()], *(de.get(m + " triplet", de[m]) for m in loss.OMOL)]
        triplet.append({**row, **{m: round(v + dh_corr, 2) for m, v in zip(lowest, three)}, "median": round(float(np.median(three)) + dh_corr, 2)})
    models = ["median", mlip.label(), *loss.OMOL]
    result = {"criterion": {"max_mae_kcal_mol": MAX_MAE, "min_right_share": MIN_ORDER, "max_gap_kcal_mol": MAX_GAP, **criterion(rows, "median")},
              "beside": {"models": {m: criterion(rows, m) for m in models[1:]},
                         "families": {f: {m: criterion([r for r in rows if r["family"] == f], m) for m in models} for f in dict.fromkeys(r["family"] for r in rows)},
                         "triplet_iron_fragments": {m: criterion(triplet, m) for m in models},
                         "triplet_rows": [{k: r[k] for k in ("name", "measured", *models)} for r in triplet if "Fe" in r["name"]]}}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"script": "scripts/benchmark/run_ligand_loss_reference.py", "units": "kcal/mol, cal/mol/K, C",
                                "t_loss": "half dissociated at 1 Torr; measured: from the measured Delta H and the calculated entropy"},
                   "result": result, "records": rows}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    for r in rows:
        print(f"{r['name']:16s} measured {r['measured']:5.1f} +- {r['uncertainty']:3.1f}  median {r['median']:6.2f}  "
              f"{[r[m] for m in models[1:]]}  dS {r['delta_s_calc_cal_mol_k']} ({r['delta_s_measured_cal_mol_k']})  T_loss {r['t_loss_c']} ({r['t_loss_measured_c']})")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "energies", "score"], required=True)
    {"relax": run_relax, "energies": run_energies, "score": run_score}[ap.parse_args().mode]()
