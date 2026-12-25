"""Reduction to the metal: does it separate the failing from the working M(NHC)(diketonate) complexes, M = Cu, Ag?

Series S07 (10.1002/chem.202103798): one NHC, five diketonates L. Delta E per metal atom of

  A  disproportionation   M(NHC)L -> 1/2 M(s) + 1/2 ML2 + NHC      (Cu only: Ag(II) is not a realistic product)
  B  ligand oxidation     M(NHC)L -> M(s) + NHC + 1/2 L-L          (L-L: C-C coupled ligand, keto or bis-enol, the lower)

M(s) and NHC are the same for every L, so they cancel when complexes of one metal are compared. The molecular models
(MACE-OMol, ORB-v3-omol) therefore give only values relative to L = acac; SevenNet-Omni also gives the solid.

Criteria fixed before the run: (1) for Cu the failing maac and dmm lie below the working acac, hfac and fod;
(2) for the same L, Ag lies below Cu.

    python scripts/benchmark/run_metal_reduction.py --mode relax                              # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_metal_reduction.py --mode energies    # MACE-OMol, ORB
    python scripts/benchmark/run_metal_reduction.py --mode aggregate
Output: database/mlip/<tag>/derived/metal_reduction.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402

OUT_PATH = mlip.derived_path("metal_reduction.json")
GEOM_CKPT = mlip.data_path("_metal_reduction_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_metal_reduction_energy_ckpt.jsonl")
SERIES_PATH = os.path.join(mlip.PROJECT_ROOT, "database", "external", "literature_matched_series_eval.json")
OMOL = ("MACE-OMol", "ORB-v3-omol")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
SEEDS = range(1, 9)
EV_TO_KCAL = 23.060548
NHC = "CC(C)(C)N1[C]N(C(C)(C)C)C=C1"
TBU, CF3, C3F7 = "C(C)(C)C", "C(F)(F)F", "C(F)(F)C(F)(F)C(F)(F)F"
LIGANDS = {"acac": ("C", "C"), "hfac": (CF3, CF3), "fod": (TBU, C3F7), "dmm": ("OC", "OC"), "maac": ("C", "OC")}

_CALC = None


def species():
    """{key: [SMILES, ...]}: the lowest energy over all SMILES and seeds of a key is used."""
    with open(SERIES_PATH, encoding="utf-8") as fh:
        series = {r["name"]: r["relax_smiles"] for r in json.load(fh)["records"] if r["series"].startswith("S07")}
    out = {"NHC": [NHC]}
    for lig, (a, b) in LIGANDS.items():
        for m in ("Cu", "Ag"):
            out[f"{m}(NHC)({lig})"] = [series[f"[{m}(NHC)({lig})]"]]
        out[f"Cu({lig})2"] = [f"O=1->[Cu+2]2(<-[O-]C({b})=CC=1{a})<-[O]=C({a})C=C({b})[O-]->2"]
        out[f"{lig}-{lig}"] = [f"O=C({a})C(C(=O){b})C(C(=O){a})C(=O){b}",
                               *(f"O=C({p})C(=C(O){q})C(=C(O){q})C(=O){p}" for p, q in dict.fromkeys([(a, b), (b, a)]))]
    return out


def bonds_kept(mol, pos, metals=("Cu", "Ag")):
    """Every bond of the SMILES is still there (M-donor within 1.3 times, others within 1.25 times the radii sum)."""
    from ase.data import covalent_radii

    for b in mol.GetBonds():
        i, j = b.GetBeginAtom(), b.GetEndAtom()
        r = covalent_radii[i.GetAtomicNum()] + covalent_radii[j.GetAtomicNum()]
        scale = 1.3 if {i.GetSymbol(), j.GetSymbol()} & set(metals) else 1.25
        if np.linalg.norm(pos[i.GetIdx()] - pos[j.GetIdx()]) > scale * r:
            return False
    return True


def _init_worker():
    global _CALC
    import torch

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.6 / WORKERS)
    _CALC = mlip.make_calculator()


def _relax_one(key, smiles, seed):
    from rdkit import Chem

    from dimer_search_v2 import relax
    from run_ligand_redistribution import _embed

    emb = _embed(smiles, seed)
    if emb is None:
        return None
    syms, pos = emb
    res = relax(syms, np.asarray(pos, dtype=float), _CALC, steps=600, fmax=0.02)
    if res is None:
        return None
    e, x, _, fmax = res
    return {"key": key, "smiles": smiles, "seed": seed, "syms": syms, "pos": np.round(x, 4).tolist(), "e_ev": e,
            "fmax": round(fmax, 4), "ok": bonds_kept(Chem.AddHs(Chem.MolFromSmiles(smiles)), x)}


def _solid_one(metal):
    """Energy per atom (eV) of the fcc metal at its relaxed lattice constant."""
    from ase.build import bulk
    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS

    at = bulk(metal, "fcc")
    at.calc = _CALC
    LBFGS(FrechetCellFilter(at), logfile=None).run(fmax=0.005, steps=200)
    return {"key": metal, "e_ev": float(at.get_potential_energy()), "a_ang": round(float(2 ** 0.5 * at.cell.lengths()[0]), 4)}


def run_relax():
    jobs = [(k, s, seed) for k, smis in species().items() for s in smis for seed in SEEDS]
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool, open(GEOM_CKPT, "w", encoding="utf-8") as fh:
        futs = [pool.submit(_solid_one, m) for m in ("Cu", "Ag")] + [pool.submit(_relax_one, *j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            if r is not None:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
            if n % 20 == 0 or n == len(futs):
                print(f"{n}/{len(futs)}", flush=True)


def _geoms():
    with open(GEOM_CKPT, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_energies():
    from ase import Atoms

    recs = [r for r in _geoms() if r.get("ok")]
    out = [{"key": r["key"], "smiles": r["smiles"], "seed": r["seed"]} for r in recs]
    for name in OMOL:
        calc = mlip.OmolSinglePoint(name)
        for r, o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1 + int(at.get_atomic_numbers().sum() % 2))  # CuL2 is a doublet
            o[name] = float(calc.get_potential_energy(at))
    with open(ENERGY_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def reaction_energies(e, solid, metal, lig):
    """{"A": ..., "B": ...} in eV per metal atom from the energies ``e`` (eV) by species key."""
    start = e[f"{metal}(NHC)({lig})"]
    out = {"B": solid + e["NHC"] + 0.5 * e[f"{lig}-{lig}"] - start}
    if metal == "Cu":
        out["A"] = 0.5 * solid + 0.5 * e[f"Cu({lig})2"] + e["NHC"] - start
    return out


def run_aggregate():
    recs = _geoms()
    solid = {r["key"]: r for r in recs if "a_ang" in r}
    best = {mlip.label(): {}}
    for r in recs:
        if r.get("ok") and r["e_ev"] < best[mlip.label()].get(r["key"], np.inf):
            best[mlip.label()][r["key"]] = r["e_ev"]
    with open(ENERGY_CKPT, encoding="utf-8") as fh:
        for o in map(json.loads, filter(str.strip, fh)):
            for name in OMOL:
                e = best.setdefault(name, {})
                e[o["key"]] = min(e.get(o["key"], np.inf), o[name])
    with open(SERIES_PATH, encoding="utf-8") as fh:
        lit = {r["name"]: r for r in json.load(fh)["records"]}
    out = []
    for metal in ("Cu", "Ag"):
        for lig in LIGANDS:
            r = lit[f"[{metal}(NHC)({lig})]"]
            rec = {"name": r["name"], "outcome": r["outcome_verified"], "tga_residue_pct": r["tga_residue_pct"], "relative_to_acac": {}}
            for model, e in best.items():
                s = solid[metal]["e_ev"] if model == mlip.label() else 0.0
                de, ref = reaction_energies(e, s, metal, lig), reaction_energies(e, s, metal, "acac")
                rec["relative_to_acac"][model] = {k: round((v - ref[k]) * EV_TO_KCAL, 2) for k, v in de.items()}
                if model == mlip.label():
                    rec["delta_e_kcal_mol"] = {k: round(v * EV_TO_KCAL, 2) for k, v in de.items()}
            out.append(rec)
    meta = {"description": "Delta E (kcal/mol per metal atom) of A: M(NHC)L -> 1/2 M(s) + 1/2 ML2 + NHC and B: M(NHC)L -> "
                           "M(s) + NHC + 1/2 L-L. delta_e_kcal_mol: SevenNet-Omni.",
            "script": "scripts/benchmark/run_metal_reduction.py", "lattice_a_ang": {k: v["a_ang"] for k, v in solid.items()}}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "records": out}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(meta["lattice_a_ang"])
    for r in out:
        print(f"{r['name']:18s} {r['outcome']:5s} {r['tga_residue_pct']} abs {r['delta_e_kcal_mol']}", r["relative_to_acac"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "energies", "aggregate"], required=True)
    {"relax": run_relax, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
