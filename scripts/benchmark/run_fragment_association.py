"""Does the metal fragment left by the loss of a neutral ligand aggregate? (follows run_neutral_ligand_loss.py)

A complex that loses its neutral ligand at the source is only a failure if the rest does not stay a volatile monomer:
InMe3(THF) leaves InMe3, itself a precursor. This script gives
Delta E of 2 R -> R2 for every fragment R with a loss temperature below T_LOSS_MAX_C.

  start structures  chelated R: M2L2n with two bridging donors, built by distance geometry (N_SEEDS seeds). Pulling two
                    finished monomers together never gave the bridged dimer (LOG.md 2026-12-25). Other R: the poses of
                    dimer_search_v2. Both: the non-bridged "void" poses.
  energies          ORB-v3-omol relaxes the dimer and the monomer; then MACE-OMol single points on both. Bridged starts
                    are all relaxed fully: after a short relaxation they are still above the "void" poses (La(thd)3:
                    +27 after 60 steps, -44 at the end). Of the other poses the lowest N_REFINE after 60 steps are. The SevenNet deformation energy of run_dimer_ensemble_v2.py is not
                    used: a ligand can move to the other metal, and the halves are then not monomers.
  reference         two relaxed monomers 25 A apart in one cell with the total spin of the dimer (lowest).

Validation: La, Gd, Er, Yb(thd)3. Tb and Dy are where the crystals change from dimer to monomer, so La and Gd should
bind and Er and Yb should not. NOT PASSED (LOG.md 2026-12-25): only La stands out, Gd = Er = Yb within the scatter of
the starts. Do not use these energies as a pass/fail criterion.

    python scripts/benchmark/run_fragment_association.py --mode build                           # main env, CPU
    .venv_mace_orb/Scripts/python scripts/benchmark/run_fragment_association.py --mode relax     # GPU, 1 process
    python scripts/benchmark/run_fragment_association.py --mode aggregate
Output: database/mlip/<tag>/derived/fragment_association.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402

OUT_PATH = mlip.derived_path("fragment_association.json")
STARTS_CKPT = mlip.data_path("_fragment_association_starts_ckpt.jsonl")  # .venv_mace_orb has no RDKit
RESULT_CKPT = mlip.data_path("_fragment_association_ckpt.jsonl")
T_LOSS_MAX_C = 300.0
REFERENCE_IDS = ("EXT-ALD-036", "EXT-ALD-107", "EXT-ALD-065", "EXT-ALD-061")  # La, Gd, Er, Yb(thd)3
N_SEEDS = 10
N_REFINE = 3
APART_ANG = 25.0
EV_TO_KCAL = 23.060548


def fragment_smiles(smiles, ligand):
    """SMILES of the complex without one neutral ``ligand`` (a key of run_neutral_ligand_loss.neutral_ligands)."""
    from rdkit import Chem

    from element_physics import _METALLOID_Z, is_coordination_center_atom

    mol = Chem.MolFromSmiles(smiles)
    centers = {a.GetIdx() for a in mol.GetAtoms() if is_coordination_center_atom(a.GetSymbol(), a.GetAtomicNum())
               and a.GetAtomicNum() not in _METALLOID_Z}
    free = Chem.RWMol(mol)
    for b in mol.GetBonds():
        if (b.GetBeginAtomIdx() in centers) != (b.GetEndAtomIdx() in centers):
            free.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    target = sorted(a.GetSymbol() for a in Chem.MolFromSmiles(ligand, sanitize=False).GetAtoms() if a.GetAtomicNum() > 1)
    for frag in Chem.GetMolFrags(free):
        if not centers & set(frag) and sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in frag) == target:
            rest = Chem.RWMol(mol)
            for i in sorted(frag, reverse=True):
                rest.RemoveAtom(i)
            return Chem.MolToSmiles(rest)
    raise ValueError(f"{ligand} not found in {smiles}")


def bridged_dimer_starts(smiles, seeds):
    """(symbols, center, [(seed, positions)]) of M2L2n in which one anionic donor of each metal also binds the other.

    Ligands and metals are separate fragments of one distance-geometry problem; only the M-donor, donor-donor, M...M
    and van der Waals bounds are added. Units: A.
    """
    from rdkit import Chem, DistanceGeometry
    from rdkit.Chem import rdDistGeom

    from element_physics import find_central_atom_intrinsic

    mono = Chem.AddHs(Chem.MolFromSmiles(smiles))
    c, n = find_central_atom_intrinsic(mono)[0], mono.GetNumAtoms()
    donors = [a.GetIdx() for a in mono.GetAtomWithIdx(c).GetNeighbors()]
    open_mol = Chem.RWMol(mono)
    for d in donors:
        open_mol.RemoveBond(c, d)
    open_mol.GetAtomWithIdx(c).SetFormalCharge(0)
    open_mol.GetAtomWithIdx(c).SetNoImplicit(True)
    two = Chem.CombineMols(open_mol.GetMol(), open_mol.GetMol())
    Chem.SanitizeMol(two)
    ligand_of = {i: k for k, f in enumerate(Chem.GetMolFrags(two)) for i in f}
    charge = {k: sum(two.GetAtomWithIdx(i).GetFormalCharge() for i in f) for k, f in enumerate(Chem.GetMolFrags(two))}
    anionic = {ligand_of[d] for d in donors if charge[ligand_of[d]] < 0
               or mono.GetBondBetweenAtoms(c, d).GetBondType() != Chem.BondType.DATIVE}  # not H2O or DME
    bridging = [d for d in donors if ligand_of[d] in anionic]
    z = [a.GetAtomicNum() for a in two.GetAtoms()]
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        b1, b2 = int(rng.choice(bridging)), int(rng.choice(bridging)) + n
        bounds = rdDistGeom.GetMoleculeBoundsMatrix(two)

        def put(i, j, lo, hi):
            i, j = min(i, j), max(i, j)
            bounds[i, j], bounds[j, i] = hi, lo

        for i in range(2 * n):
            for j in range(i + 1, 2 * n):
                if ligand_of[i] != ligand_of[j]:
                    has_h, has_m = 1 in (z[i], z[j]), z[c] in (z[i], z[j])
                    put(i, j, (2.7 if has_h else 3.0) if has_m else (2.3 if has_h else 3.1), 40.0)
        for metal, own in ((c, donors + [b2]), (c + n, [d + n for d in donors] + [b1])):
            for k, d in enumerate(own):
                r = covalent_radii[z[c]] + covalent_radii[z[d]]
                put(metal, d, 0.93 * r, (1.06 if d in (b1, b2) else 1.0) * r)
                for e in own[k + 1:]:
                    if ligand_of[d] != ligand_of[e]:
                        put(d, e, 2.6, 1.98 * r)
        put(c, c + n, 3.6, 4.3)
        DistanceGeometry.DoTriangleSmoothing(bounds)
        params = rdDistGeom.EmbedParameters()
        params.useRandomCoords, params.randomSeed, params.maxIterations = True, int(seed), 20
        params.embedFragmentsSeparately, params.enforceChirality, params.ignoreSmoothingFailures = False, False, True
        params.SetBoundsMat(bounds)
        trial = Chem.Mol(two)
        if rdDistGeom.EmbedMolecule(trial, params) >= 0:
            out.append((seed, trial.GetConformer().GetPositions()))
    return [a.GetSymbol() for a in two.GetAtoms()][:n], c, out


def fragments():
    """{key: {name, smiles, center_sym, mono: geometry, from: [reactions]}}; equal formulas are one fragment."""
    import run_neutral_ligand_loss as nl
    from element_physics import close_kappa1_chelates

    loss = {(r["id"], r["ligand"]): r for r in nl._read(nl.OUT_PATH)["records"]}
    geoms = {g["id"]: g for g in nl._read(mlip.derived_path("ensemble_geoms_198.json"))["records"]}
    smiles = {i: close_kappa1_chelates(g["smiles"]) for i, g in geoms.items()}
    smiles.update({"series:" + r["name"]: r["relax_smiles"] for r in nl._read(nl.SERIES_PATH)["records"]})
    out = {}
    for r in nl.reactions():
        t = loss[(r["id"], r["ligand"])]["t_loss_median_c"]
        if t is None or t >= T_LOSS_MAX_C:
            continue
        rest = r["geoms"][1]
        key = Atoms(rest["symbols"]).get_chemical_formula()
        f = out.setdefault(key, {"smiles": fragment_smiles(smiles[r["id"]], r["ligand"]), "mono": rest, "from": []})
        if rest["e_ev"] < f["mono"]["e_ev"]:
            f["mono"] = rest
        f["from"].append({"id": r["id"], "name": r["name"], "ligand": r["ligand"], "t_loss_median_c": t})
    dimers = nl._read(mlip.derived_path("ensemble_dimer_v2.json"))["records"]
    for i in REFERENCE_IDS:
        mono = {"symbols": geoms[i]["syms"], "pos": dimers[i][mlip.label()]["mono_pos"]}
        out[Atoms(mono["symbols"]).get_chemical_formula()] = {"smiles": smiles[i], "mono": mono, "from": [], "reference": geoms[i]["name"]}
    return out


def run_build():
    from rdkit import Chem

    from dimer_search_v2 import build_poses
    from element_physics import chelate_groups, find_central_atom_intrinsic

    with open(STARTS_CKPT, "w", encoding="utf-8") as fh:
        for key, f in fragments().items():
            mol = Chem.MolFromSmiles(f["smiles"])
            c, sym, _ = find_central_atom_intrinsic(mol)
            syms, pos = f["mono"]["symbols"], np.asarray(f["mono"]["pos"], dtype=float)
            c_mono = syms.index(sym)
            poses = build_poses(syms, pos, c_mono)
            starts = []
            if chelate_groups(mol, c):
                poses = [p for p in poses if p[0].startswith("void")]
                dg_syms, dg_c, built = bridged_dimer_starts(f["smiles"], range(1, N_SEEDS + 1))
                assert sorted(dg_syms) == sorted(syms), key
                starts += [{"pose": f"bridged_{s}", "syms": dg_syms, "center": dg_c, "pos": p.round(4).tolist()} for s, p in built]
            starts += [{"pose": n, "syms": syms, "center": c_mono, "pos": p.round(4).tolist()} for n, p in poses]
            fh.write(json.dumps({"key": key, "mono": {"symbols": syms, "pos": pos.tolist()}, "starts": starts}) + "\n")
            print(key, f["smiles"][:60], len(syms), "atoms,", len(starts), "starts", flush=True)


def _atoms(syms, pos):
    at = Atoms(syms, positions=np.asarray(pos, dtype=float))
    at.info.update(charge=0, spin=1 + int(at.get_atomic_numbers().sum() % 2))
    return at


def _relax(calc, syms, pos, steps):
    from ase.optimize import LBFGS

    at = _atoms(syms, pos)
    at.calc = calc
    LBFGS(at, logfile=None, maxstep=0.1).run(fmax=0.04, steps=steps)
    return float(at.get_potential_energy()), at.get_positions(), float(np.linalg.norm(at.get_forces(), axis=1).max())


def _apart(syms, pos):
    pos = np.asarray(pos) - np.mean(pos, axis=0)
    return syms + syms, np.vstack([pos, pos + [APART_ANG, 0.0, 0.0]])


def ligands_intact(syms, pos, center, start):
    """No bond inside a ligand of the start structure is broken (M-donor bonds may change)."""
    from dimer_search_v2 import _bonds

    n, x, x0 = len(syms), np.asarray(pos), np.asarray(start)
    return all(np.linalg.norm(x[i + off] - x[j + off]) < 1.3 * np.linalg.norm(x0[i + off] - x0[j + off])
               for off in (0, n) for i, j, _ in _bonds(syms, x0[off:off + n]) if center not in (i, j))


def run_relax():
    import torch

    torch.set_num_threads(2)
    done = set()
    if os.path.exists(RESULT_CKPT):
        with open(RESULT_CKPT, encoding="utf-8") as fh:
            done = {json.loads(line)["key"] for line in fh if line.strip()}
    with open(STARTS_CKPT, encoding="utf-8") as fh:
        todo = [o for o in map(json.loads, filter(str.strip, fh)) if o["key"] not in done]
    mace = mlip.OmolSinglePoint("MACE-OMol")  # also sets the GPU memory cap of this process
    orb = mlip.make_omol_calculator("ORB-v3-omol")
    for job in todo:
        t0 = time.time()
        _, mono, fmax_mono = _relax(orb, job["mono"]["symbols"], job["mono"]["pos"], 400)
        ref = _atoms(*_apart(job["mono"]["symbols"], mono))
        ref.calc = orb
        e_ref = float(ref.get_potential_energy())
        bridged = [(None, s, s["pos"]) for s in job["starts"] if s["pose"].startswith("bridged")]
        screened = []
        for s in job["starts"][len(bridged):]:
            e, pos, _ = _relax(orb, s["syms"] * 2, s["pos"], 60)
            if ligands_intact(s["syms"], pos, s["center"], s["pos"]):
                screened.append((e, s, pos))
        screened.sort(key=lambda q: q[0])
        torch.cuda.empty_cache()
        e_ref_mace = mace.get_potential_energy(ref)
        found = []
        for _, s, pos in bridged + screened[:N_REFINE]:
            e, x, fmax = _relax(orb, s["syms"] * 2, pos, 600)
            if not ligands_intact(s["syms"], x, s["center"], s["pos"]):
                continue
            found.append({"pose": s["pose"], "syms": s["syms"], "center": s["center"], "pos": x.round(4).tolist(),
                          "fmax": round(fmax, 3), "ORB-v3-omol": round((e - e_ref) * EV_TO_KCAL, 2),
                          "MACE-OMol": round((mace.get_potential_energy(_atoms(s["syms"] * 2, x)) - e_ref_mace) * EV_TO_KCAL, 2)})
        found.sort(key=lambda r: r["ORB-v3-omol"])
        with open(RESULT_CKPT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": job["key"], "fmax_mono": round(fmax_mono, 3), "n_starts": len(job["starts"]),
                                 "dimers": found}) + "\n")
        print(job["key"], [(r["pose"], r["ORB-v3-omol"], r["MACE-OMol"]) for r in found], f"{time.time() - t0:.0f}s", flush=True)


def run_aggregate():
    with open(RESULT_CKPT, encoding="utf-8") as fh:
        results = {o["key"]: o for o in map(json.loads, filter(str.strip, fh))}
    out = []
    for key, f in fragments().items():
        res = results[key]
        best = res["dimers"][0]
        n, x, c = len(best["syms"]), np.asarray(best["pos"]), best["center"]
        r_c = covalent_radii[atomic_numbers[best["syms"][c]]]
        cn = [int(sum(np.linalg.norm(x[m] - x[j]) < 1.25 * (r_c + covalent_radii[atomic_numbers[(best["syms"] * 2)[j]]])
                      for j in range(2 * n) if j not in (c, c + n) and (best["syms"] * 2)[j] != "H")) for m in (c, c + n)]
        out.append({"fragment": key, "smiles": f["smiles"], **({"reference": f["reference"]} if "reference" in f else {}),
                    "from": f["from"], "de_dimer_kcal_mol": {m: best[m] for m in ("ORB-v3-omol", "MACE-OMol")},
                    "pose": best["pose"], "coordination_numbers": cn, "m_m_ang": round(float(np.linalg.norm(x[c] - x[c + n])), 2),
                    "other_minima_orb": [r["ORB-v3-omol"] for r in res["dimers"][1:]], "fmax": best["fmax"],
                    "n_starts": res["n_starts"],
                    "dimer": {"symbols": best["syms"] * 2, "pos": best["pos"]}})
    out.sort(key=lambda r: r["de_dimer_kcal_mol"]["ORB-v3-omol"])
    meta = {"description": "2 R -> R2 of the metal fragment R left by the loss of a neutral ligand, and La/Gd/Er/Yb(thd)3 as "
                           "validation. ORB-v3-omol minima, MACE-OMol single points on them.",
            "script": "scripts/benchmark/run_fragment_association.py", "n": len(out)}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "records": out}, fh, ensure_ascii=False)
        fh.write("\n")
    for r in out:
        print(r["fragment"], r["de_dimer_kcal_mol"], r["pose"], "CN", r["coordination_numbers"], "M..M", r["m_m_ang"],
              r["other_minima_orb"], r.get("reference") or [f"{x['name']} ({x['t_loss_median_c']:.0f} C)" for x in r["from"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["build", "relax", "aggregate"], required=True)
    {"build": run_build, "relax": run_relax, "aggregate": run_aggregate}[ap.parse_args().mode]()
