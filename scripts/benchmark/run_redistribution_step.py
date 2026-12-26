"""One-step ligand redistribution: does its energy follow the redistribution reported in the literature?

ligand_redistribution.json holds the split into the homoleptics. The reported reaction exchanges one ligand:

    2 M(A)_a(B)_b -> M(A)_{a+1}(B)_{b-1} + M(A)_{a-1}(B)_{b+1}      Delta E in kcal/mol per mol of the starting complex

Literature: RSn(NMe2)3 -> 1/2 R2Sn(NMe2)2 + 1/2 Sn(NMe2)4 is seen at about 45 C for R = Me, 110 C for iPr, and only at
higher temperature for tBu (US12545693B2). InEtMe2 is an equilibrium mixture with InMe3 and InEt3 (US20030181745A1), and
Et/Me exchange on Ga is fast (10.1016/S0039-6028(99)01213-3).

Criteria fixed before the run:
  (1) MeSn < iPrSn < tBuSn in each of the three models;
  (2) the four compounds reported to redistribute (MeSn, iPrSn, InEtMe2, GaEt2Me) lie below 3 kcal/mol in the median.
      iPrSn(NMe2)3 with 4 mol% Sn(NMe2)4 at 112 C is Delta G = 2.4 kcal/mol, if that is the equilibrium.
Known before the run: Ru(CpEt)(CpMe) has 0.3 and is used as one compound. A low value can therefore only mean that
redistribution is possible; a high value (> 3) can clear a molecule.

    python scripts/benchmark/run_redistribution_step.py --mode relax                              # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_redistribution_step.py --mode energies    # MACE-OMol, ORB
    python scripts/benchmark/run_redistribution_step.py --mode aggregate
Output: database/mlip/<tag>/derived/redistribution_step.json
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
import run_ligand_redistribution as rl  # noqa: E402

OUT_PATH = mlip.derived_path("redistribution_step.json")
GEOM_CKPT = mlip.data_path("_redistribution_step_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_redistribution_step_energy_ckpt.jsonl")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
SEEDS = range(1, 9)
LITERATURE = {  # name: (SMILES, what is reported)
    "MeSn(NMe2)3": ("C[Sn](N(C)C)(N(C)C)N(C)C", "from about 45 C"),
    "iPrSn(NMe2)3": ("CC(C)[Sn](N(C)C)(N(C)C)N(C)C", "from about 110 C"),
    "tBuSn(NMe2)3": ("CC(C)(C)[Sn](N(C)C)(N(C)C)N(C)C", "at higher temperature than iPr"),
}
REPORTED_DB = {"InEtMe2": "equilibrium mixture", "GaEt2Me": "fast exchange"}
SKIP = {"EXP_22": "ring slips in every model", "EXT-ALD-191": "acyclic pi ligand drawn eta1"}


def reactions():
    """[{name, reported, heteroleptic_smiles, products}]: the literature series, then the DB molecules."""
    from ligand_redistribution import enumerate_redistribution

    todo = [(n, s, rep) for n, (s, rep) in LITERATURE.items()]
    todo += [(r["name"], r["smiles"], REPORTED_DB.get(r["name"])) for r in rl._reactions() if r["id"] not in SKIP]
    out = []
    for name, smiles, reported in todo:
        r = enumerate_redistribution(smiles, one_step=True)
        if r["applicable"] and r["n_total"] > 2:  # with two ligands the stored split is the same reaction
            out.append({"name": name, "reported": reported, **r})
    return out


def intact(smiles, pos):
    """No ligand left the metal and no bond inside a ligand broke; a chelate may have opened one arm."""
    from ase.data import covalent_radii
    from rdkit import Chem

    from element_physics import close_kappa1_chelates, find_central_atom_intrinsic

    mol = Chem.AddHs(Chem.MolFromSmiles(close_kappa1_chelates(smiles)))
    c = find_central_atom_intrinsic(mol)[0]
    ratio = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): np.linalg.norm(pos[b.GetBeginAtomIdx()] - pos[b.GetEndAtomIdx()])
             / (covalent_radii[b.GetBeginAtom().GetAtomicNum()] + covalent_radii[b.GetEndAtom().GetAtomicNum()]) for b in mol.GetBonds()}
    if any(x > 1.25 for ij, x in ratio.items() if c not in ij):
        return False
    rw = Chem.RWMol(mol)
    for i, j in ratio:
        if c in (i, j):
            rw.RemoveBond(i, j)
    frags = [set(f) for f in Chem.GetMolFrags(rw.GetMol(), sanitizeFrags=False) if c not in f]
    return all(min(x for ij, x in ratio.items() if c in ij and set(ij) & f) <= 1.3 for f in frags)


def _relax_one(smiles, seed):
    from dimer_search_v2 import relax

    emb = rl._embed(smiles, seed)
    if emb is None:
        return None
    syms, pos = emb
    res = relax(syms, np.asarray(pos, dtype=float), rl._CALC, steps=600, fmax=0.02)
    if res is None:
        return None
    e, x, _, fmax = res
    return {"smiles": smiles, "start": seed, "syms": syms, "pos": np.round(x, 4).tolist(), "e_ev": e, "fmax": round(fmax, 4),
            "ok": rl._has_cp(smiles) or intact(smiles, x)}


def _relax_pi(smiles, pos, eta5):
    rl._SPECIES = {smiles: {"pos": pos}}
    r = rl._relax_variant((smiles, eta5))
    return {"smiles": smiles, "start": f"eta5 {list(eta5)}", "syms": r["syms"], "pos": r["pos"], "e_ev": r["e_sevenn_ev"],
            "fmax": round(r["fmax"], 4), "hapticity": r["hapticity"], "ok": all(h in (1, 5) for h in r["hapticity"])}


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_relax():
    """Relax every species from SEEDS; Cp species again from eta5 variants of their lowest eta1 minimum."""
    from rdkit import Chem

    from element_physics import find_central_atom_intrinsic
    from hapticity import cp_ligands, hapticity_variants

    species = sorted({s for r in reactions() for s in (r["heteroleptic_smiles"], *(p["smiles"] for p in r["products"]))})
    done = {(r["smiles"], str(r["start"])) for r in _read(GEOM_CKPT)}
    with ProcessPoolExecutor(WORKERS, initializer=rl._init_worker, initargs=(WORKERS,)) as pool, open(GEOM_CKPT, "a", encoding="utf-8") as fh:
        def collect(futs):
            for n, fut in enumerate(as_completed(futs), start=1):
                r = fut.result()
                if r is not None:
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                if n % 20 == 0 or n == len(futs):
                    print(f"{n}/{len(futs)}", flush=True)

        collect([pool.submit(_relax_one, s, k) for s in species for k in SEEDS if (s, str(k)) not in done])
        jobs = []
        for s in filter(rl._has_cp, species):
            low = min((r for r in _read(GEOM_CKPT) if r["smiles"] == s and not isinstance(r["start"], str)), key=lambda r: r["e_ev"])
            mol = Chem.MolFromSmiles(s)
            n_cp = len(cp_ligands(mol, find_central_atom_intrinsic(mol)[0]))
            jobs += [(s, low["pos"], v) for v in hapticity_variants(n_cp) if (s, f"eta5 {list(v)}") not in done]
        collect([pool.submit(_relax_pi, *j) for j in jobs])


def run_energies():
    from ase import Atoms

    recs = [r for r in _read(GEOM_CKPT) if r["ok"]]
    out = [{"smiles": r["smiles"], "start": r["start"]} for r in recs]
    for name in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(name)
        for r, o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1)  # every species is closed-shell (d0 or d10)
            o[name] = float(calc.get_potential_energy(at))
    with open(ENERGY_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def run_aggregate():
    best = {}
    for r in _read(GEOM_CKPT):
        if r["ok"]:
            e = best.setdefault(mlip.label(), {})
            e[r["smiles"]] = min(e.get(r["smiles"], np.inf), r["e_ev"])
    for r in _read(ENERGY_CKPT):
        for name in rl.OMOL_MODELS:
            e = best.setdefault(name, {})
            e[r["smiles"]] = min(e.get(r["smiles"], np.inf), r[name])
    out = []
    for r in reactions():
        de = {m: round((sum(p["coef"] * e[p["smiles"]] for p in r["products"]) - e[r["heteroleptic_smiles"]]) * rl.EV_TO_KCAL, 2)
              for m, e in best.items()}
        out.append({"name": r["name"], "center": r["center"], "reported": r["reported"], "smiles": r["heteroleptic_smiles"],
                    "products": [p["smiles"] for p in r["products"]], "delta_e_kcal_mol": de,
                    "median_kcal_mol": round(float(np.median(list(de.values()))), 2)})
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Delta E (kcal/mol per mol of the starting complex) of the one-step redistribution "
                                               "2 M(A)a(B)b -> M(A)a+1(B)b-1 + M(A)a-1(B)b+1.",
                                "script": "scripts/benchmark/run_redistribution_step.py"}, "records": out}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    for r in sorted(out, key=lambda r: r["median_kcal_mol"]):
        print(f"{r['name']:32s} {r['median_kcal_mol']:7.2f} {list(r['delta_e_kcal_mol'].values())} {r['reported'] or ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "energies", "aggregate"], required=True)
    {"relax": run_relax, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
