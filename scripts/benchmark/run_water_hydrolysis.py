"""Reaction with water as a stand-in for the surface reaction (docs/physics_filter_ideas.md, item 18): second step, energies

Does the gas-phase energy of M-L + H2O -> M-OH + H-L tell the precursors that grow an oxide with water from those of the same metal that
do not? Outcomes and pairs: run_water_reactivity.py (20 pairs, 7 metals, 10 failed and 13 working compounds).

  exchange  judged. Delta E of replacing one ligand by OH, averaged over the ligands of the complex (only Ti(CpMe5)(OMe)3 has two kinds;
            the film needs all of them to leave). Two molecules on both sides, so most of the entropy cancels and Delta E is used.
            Lower is expected for the working compound
  binding   not judged. Delta E of M(L)n + H2O -> M(L)n(OH2) with a M-O bond (within 1.3 times the sum of the covalent radii), 0 if no
            such minimum is found: a shielded metal or a weak Lewis acid does not hold the water. Stronger is expected for the working compound
  complete  not judged. Delta E per ligand of replacing all ligands; M(OH)n cancels within a pair

Structures: lowest of 7 starts (21 if only one of them reached the lowest structure), gas-phase monomers (oligomers and surfaces are not modeled), SevenNet + D3(BJ), no MD, no search for
barriers. Check, not judged: MACE-OMol and ORB-v3-omol single points on these structures, lowest of the possible spins for Fe(II) and
Ni(II), which SevenNet does not know.

Criteria fixed before any energy was calculated (2026-12-29), for the exchange energy of SevenNet + D3:
  1  the order is right in at least 75 % of the pairs
  2  better than the plain rule "a beta-diketonate does not react with water": that rule is right in 9 pairs and cannot decide 11, which is
     14.5 of 20 with half a point each, so criterion 1 alone already beats it. Asked in addition: right in at least 75 % of those 11
FAILED: 11 of 20, 4 of 11. The check models give 15 of 20 and 6 of 11 (LOG.md 2026-12-29).
A published counterexample was known: Ti(CpMe5)(OMe)3 is favored over Ti(OMe)4 but does not grow (Zydor and Elliott 2011).

    python scripts/benchmark/run_water_hydrolysis.py --mode relax                              # main env, GPU, 2 workers
    python scripts/benchmark/run_water_hydrolysis.py --mode adducts                            # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_water_hydrolysis.py --mode energies    # MACE-OMol, ORB
    python scripts/benchmark/run_water_hydrolysis.py --mode aggregate
Output: database/mlip/<tag>/derived/water_hydrolysis.json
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
from run_water_reactivity import DATA, pairs  # noqa: E402

with open(os.path.join(os.path.dirname(DATA), "water_limit_test.json"), encoding="utf-8") as _fh:
    LIMIT_TEST = json.load(_fh)["records"]  # calculated by run_water_barriers.py only

OUT_PATH = mlip.derived_path("water_hydrolysis.json")
CKPT = {m: mlip.data_path(f"_water_hydrolysis_{m}_ckpt.jsonl") for m in ("relax", "adducts", "energies")}
OMOL = ("MACE-OMol", "ORB-v3-omol")
JUDGED = "SevenNet + D3"
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
SEEDS, SEEDS_PLAIN = range(1, 6), range(101, 103)  # plain: ETKDG without the placed donors, for another coordination geometry
MORE, MORE_PLAIN = range(6, 16), range(103, 107)  # for a species whose lowest structure was reached from one start only
SINGLE_KCAL = 1.0  # the next one lies at least this much higher
N_DIRECTIONS = 4  # starts of the water molecule
SHARE = 0.75
TBU = "C(C)(C)C"
# ligand: (SMILES with the donors mapped as :1, charge -1 if they are drawn dative; H-L, all isomers tried)
LIGANDS = {
    "thd": (f"CC(C)(C)C([O-:1])=CC(=[O:1]){TBU}", [f"CC(C)(C)/C(O)=C/C(=O){TBU}", f"CC(C)(C)C(=O)CC(=O){TBU}"]),
    "hfac": ("FC(F)(F)C([O-:1])=CC(=[O:1])C(F)(F)F", ["FC(F)(F)/C(O)=C/C(=O)C(F)(F)F", "FC(F)(F)C(=O)CC(=O)C(F)(F)F"]),
    "tBu2amd": (f"CC(C)(C)[N-:1]C(C)=[N:1]{TBU}", [f"CC(C)(C)NC(C)=N{TBU}"]),
    "DPDMG": ("CC(C)[N-:1]C(N(C)C)=[N:1]C(C)C", ["CC(C)NC(N(C)C)=NC(C)C"]),
    "enaminolate": (f"C[N:1](C)C=C([O-:1]){TBU}", [f"CN(C)CC(=O){TBU}", f"CN(C)C=C(O){TBU}"]),
    "triazenide": ("CC(C)[N-:1]N=[N:1]C(C)C", ["CC(C)NN=NC(C)C"]),
    "Cp": ("[cH:1]1[cH:1][cH:1][cH:1][cH-:1]1", ["C1=CCC=C1"]),
    "CpMe": ("C[c:1]1[cH:1][cH:1][cH:1][cH-:1]1", ["CC1=CC=CC1", "CC1=CCC=C1", "CC1C=CC=C1"]),
    "CpEt": ("CC[c:1]1[cH:1][cH:1][cH:1][cH-:1]1", ["CCC1=CC=CC1", "CCC1=CCC=C1", "CCC1C=CC=C1"]),
    "CpMe5": ("C[c:1]1[c:1](C)[c:1](C)[c:1](C)[c-:1]1C", ["CC1=C(C)C(C)C(C)=C1C"]),
    "Cl": ("[Cl:1]", ["Cl"]), "Me": ("[CH3:1]", ["C"]), "Et": ("C[CH2:1]", ["CC"]), "Ph": ("[c:1]1ccccc1", ["c1ccccc1"]),
    "CH2SiMe3": ("C[Si](C)(C)[CH2:1]", ["C[Si](C)(C)C"]), "OMe": ("C[O:1]", ["CO"]), "OiPr": ("CC(C)[O:1]", ["CC(C)O"]),
    "OCMe2iPr": ("CC(C)C(C)(C)[O:1]", ["CC(C)C(C)(C)O"]), "NMe2": ("C[N:1]C", ["CNC"]), "OEt": ("CC[O:1]", ["CCO"]), "OH": ("[OH:1]", ["O"]),
}
COMPOUNDS = {
    "Er(thd)3": ("Er", ["thd"] * 3), "Er(tBu2amd)3": ("Er", ["tBu2amd"] * 3), "Er(CpMe)3": ("Er", ["CpMe"] * 3),
    "Er(DPDMG)3": ("Er", ["DPDMG"] * 3), "Er(NMe2CHCOtBu)3": ("Er", ["enaminolate"] * 3),
    "FeCp2": ("Fe", ["Cp"] * 2), "Fe(tBu2amd)2": ("Fe", ["tBu2amd"] * 2),
    "BiPh3": ("Bi", ["Ph"] * 3), "Bi(CH2SiMe3)3": ("Bi", ["CH2SiMe3"] * 3), "Bi(OCMe2iPr)3": ("Bi", ["OCMe2iPr"] * 3),
    "In(thd)3": ("In", ["thd"] * 3), "In(hfac)3": ("In", ["hfac"] * 3), "InCl3": ("In", ["Cl"] * 3), "InMe3": ("In", ["Me"] * 3),
    "In(triazenide)3": ("In", ["triazenide"] * 3),
    "Ni(EtCp)2": ("Ni", ["CpEt"] * 2), "Ni(tBu2amd)2": ("Ni", ["tBu2amd"] * 2),
    "Ti(CpMe5)(OMe)3": ("Ti", ["CpMe5"] + ["OMe"] * 3), "Ti(OMe)4": ("Ti", ["OMe"] * 4), "Ti(OiPr)4": ("Ti", ["OiPr"] * 4),
    "Ti(NMe2)4": ("Ti", ["NMe2"] * 4), "SnEt4": ("Sn", ["Et"] * 4), "Sn(NMe2)4": ("Sn", ["NMe2"] * 4),
}
SPINS = {"Er": (4,), "Fe": (1, 3, 5), "Ni": (1, 3)}  # multiplicities tried by the check models; 1 for all others

_CALC = None


def complex_smiles(metal, ligands):
    """SMILES of the complex; ligands with a charge are bound by dative bonds from every mapped donor, the others by a single bond."""
    from rdkit import Chem

    rw = Chem.RWMol(Chem.MolFromSmiles(f"[{metal}]"))
    for lig in ligands:
        frag = Chem.MolFromSmiles(LIGANDS[lig][0])
        dative, start = Chem.GetFormalCharge(frag) < 0, rw.GetNumAtoms()
        rw.InsertMol(frag)
        for a in list(rw.GetAtoms())[start:]:
            if a.GetAtomMapNum():
                a.SetAtomMapNum(0)
                a.SetNumRadicalElectrons(0)
                rw.AddBond(a.GetIdx(), 0, Chem.BondType.DATIVE if dative else Chem.BondType.SINGLE)
        if dative:
            rw.GetAtomWithIdx(0).SetFormalCharge(rw.GetAtomWithIdx(0).GetFormalCharge() + 1)
    rw.GetAtomWithIdx(0).SetNumRadicalElectrons(0)
    Chem.SanitizeMol(rw)
    return Chem.MolToSmiles(rw)


def exchanged(name, lig):
    """Ligands of the complex after one ligand is replaced by OH."""
    out = list(COMPOUNDS[name][1])
    out[out.index(lig)] = "OH"
    return out


def species():
    """{key: [SMILES, ...]}: complexes, complexes with one OH, hydroxides and free ligands; the lowest energy of a key is used."""
    out = {f"H-{lig}": smiles for lig, (_, smiles) in LIGANDS.items()}
    for name, (metal, ligands) in COMPOUNDS.items():
        out[name] = [complex_smiles(metal, ligands)]
        for lig in dict.fromkeys(ligands):
            out[f"{name} {lig}->OH"] = [complex_smiles(metal, exchanged(name, lig))]
        out[f"{metal}(OH){len(ligands)}"] = [complex_smiles(metal, ["OH"] * len(ligands))]
    return out


def embed(smiles, seed):
    """(symbols, positions) of a start structure."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from element_physics import find_central_atom_intrinsic, hapto_groups
    from hapticity import embed_hapto_3d

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    syms, metal = [a.GetSymbol() for a in mol.GetAtoms()], {m for m, _ in COMPOUNDS.values()} | {r["metal"] for r in LIMIT_TEST}
    if not metal & set(syms):  # free ligand
        return syms, mol.GetConformer(AllChem.EmbedMolecule(mol, randomSeed=seed)).GetPositions()
    if seed > 100:  # SEEDS_PLAIN, MORE_PLAIN
        try:
            ok = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True, ignoreSmoothingFailures=True)
        except RuntimeError:  # RDKit >= 2026.09 raises on inconsistent bounds instead of returning -1
            return None
        return None if ok < 0 else (syms, mol.GetConformer().GetPositions())
    center = find_central_atom_intrinsic(mol)[0]
    if hapto_groups(mol, center):
        pos = embed_hapto_3d(mol, center, seed)
        return None if pos is None else (syms, pos)
    return rl._embed(smiles, seed)


def _init_worker():
    global _CALC
    import torch
    from ase.calculators.mixing import SumCalculator

    from run_vaporization import d3_calculator

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.6 / WORKERS)
    _CALC = SumCalculator([mlip.make_calculator(), d3_calculator()])


def _relax(syms, pos):
    import torch

    from dimer_search_v2 import relax

    torch.cuda.empty_cache()
    res = relax(syms, pos, _CALC, steps=600, fmax=0.02)
    return None if res is None else {"syms": syms, "pos": np.round(res[1], 4).tolist(), "e_ev": res[0], "fmax": round(res[3], 4)}


def _relax_one(key, smiles, seed):
    from ase.data import covalent_radii
    from rdkit import Chem

    from run_redistribution_step import intact

    start = embed(smiles, seed)
    r = None if start is None else _relax(list(start[0]), start[1])
    if r is None:
        return {"key": key, "smiles": smiles, "seed": seed, "ok": False}
    pos = np.array(r["pos"])
    if key.startswith("H-"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        ok = all(np.linalg.norm(pos[b.GetBeginAtomIdx()] - pos[b.GetEndAtomIdx()])
                 < 1.25 * (covalent_radii[b.GetBeginAtom().GetAtomicNum()] + covalent_radii[b.GetEndAtom().GetAtomicNum()]) for b in mol.GetBonds())
    else:
        ok = bool(intact(smiles, pos))
    return {"key": key, "smiles": smiles, "seed": seed, **r, "ok": ok}


def open_directions(syms, pos, center, n):
    """n unit vectors from the metal, at least 60 degrees apart, the ones farthest in angle from every atom first."""
    rel = np.delete(pos - pos[center], center, axis=0)
    rel = rel / np.linalg.norm(rel, axis=1)[:, None]
    k = np.arange(500)
    phi, theta = np.arccos(1 - 2 * (k + 0.5) / 500), np.pi * (1 + 5 ** 0.5) * k
    dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
    out = []
    for i in np.argsort(np.max(dirs @ rel.T, axis=1)):
        if all(dirs[i] @ d < 0.5 for d in out):
            out.append(dirs[i])
        if len(out) == n:
            break
    return out


def _adduct_one(name, mono, k):
    from ase.data import atomic_numbers, covalent_radii

    syms, pos, metal = mono["syms"], np.array(mono["pos"]), COMPOUNDS[name][0]
    c = syms.index(metal)
    r_mo = covalent_radii[atomic_numbers[metal]] + covalent_radii[8]
    u = open_directions(syms, pos, c, N_DIRECTIONS)[k]
    side = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    o = pos[c] + r_mo * u
    h = [o + 0.59 * u + s * 0.76 * side / np.linalg.norm(side) for s in (1, -1)]
    r = _relax(syms + ["O", "H", "H"], np.vstack([pos, o, h]))
    if r is None:
        return {"key": name, "seed": k, "ok": False}
    x, n = np.array(r["pos"]), len(syms)
    d = float(np.linalg.norm(x[n] - x[c]))
    whole = all(np.linalg.norm(x[n] - x[n + i]) < 1.2 for i in (1, 2))
    return {"key": name, "seed": k, **r, "d_mo_ang": round(d, 3), "water_whole": whole, "ok": bool(whole and d <= 1.3 * r_mo)}


def _read(mode):
    if not os.path.exists(CKPT[mode]):
        return []
    with open(CKPT[mode], encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _pool(mode, fn, jobs):
    if not jobs:
        return
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool, open(CKPT[mode], "a", encoding="utf-8") as fh:
        for n, fut in enumerate(as_completed([pool.submit(fn, *j) for j in jobs]), start=1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)


def run_relax():
    def todo(keys, seeds):
        done = {(r["key"], r["smiles"], r["seed"]) for r in _read("relax")}
        return [(k, s, seed) for k in keys for s in species()[k] for seed in seeds if (k, s, seed) not in done]

    first = (*SEEDS, *SEEDS_PLAIN)
    _pool("relax", _relax_one, todo(species(), first))
    single = []
    for k in species():
        e = sorted(r["e_ev"] for r in _read("relax") if r["key"] == k and r["seed"] in first and r["ok"])
        if len(e) < 2 or (e[1] - e[0]) * rl.EV_TO_KCAL > SINGLE_KCAL:
            single.append(k)
    print("more starts for", single, flush=True)
    _pool("relax", _relax_one, todo(single, (*MORE, *MORE_PLAIN)))


def lowest(mode):
    """{key: lowest intact record}"""
    best = {}
    for r in _read(mode):
        if r["ok"] and (r["key"] not in best or r["e_ev"] < best[r["key"]]["e_ev"]):
            best[r["key"]] = r
    return best


def run_adducts():
    done, mono = {(r["key"], r["seed"]) for r in _read("adducts")}, lowest("relax")
    _pool("adducts", _adduct_one, [(n, mono[n], k) for n in COMPOUNDS for k in range(N_DIRECTIONS) if (n, k) not in done])


def _structures():
    """{key: record}: the lowest structure of every species, adducts as "<compound> + H2O"."""
    return {**lowest("relax"), **{f"{k} + H2O": r for k, r in lowest("adducts").items()}}


def run_energies():
    from ase import Atoms

    todo = _structures()
    out = {k: {"key": k, "geometry": mlip.geometry_hash([r["syms"], r["pos"]])} for k, r in todo.items()}
    for name in OMOL:
        calc = mlip.OmolSinglePoint(name)
        for k, r in todo.items():
            e = {}
            for spin in next((s for m, s in SPINS.items() if m in r["syms"]), (1,)):
                at = Atoms(r["syms"], positions=r["pos"])
                at.info.update(charge=0, spin=spin)
                for c in calc._calcs.values():
                    c.reset()  # ASE returns the cached energy if only the spin changes
                e[spin] = float(calc.get_potential_energy(at))
            out[k][name] = min(e.values())
            out[k][f"{name} spin"] = min(e, key=e.get)
        print(name, len(todo), "structures,", calc.n_cpu_fallback, "on the CPU", flush=True)
    with open(CKPT["energies"], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out.values())


def terms(e, name):
    """Exchange (mean and per ligand), complete exchange per ligand and water binding in kcal/mol from the energies e (eV) by key."""
    metal, ligands = COMPOUNDS[name]
    first = {lig: (e[f"{name} {lig}->OH"] + e[f"H-{lig}"] - e[name] - e["H-OH"]) * rl.EV_TO_KCAL for lig in dict.fromkeys(ligands)}
    n = len(ligands)
    total = e[f"{metal}(OH){n}"] + sum(e[f"H-{lig}"] for lig in ligands) - e[name] - n * e["H-OH"]
    bound = e.get(f"{name} + H2O")
    return {"exchange": sum(first[lig] for lig in ligands) / n, "exchange_per_ligand": first, "complete": total / n * rl.EV_TO_KCAL,
            "binding": 0.0 if bound is None else (bound - e[name] - e["H-OH"]) * rl.EV_TO_KCAL}


def score(values, found):
    """(pairs with the lower value for the working compound, number of pairs)"""
    return sum(values[b["name"]] < values[a["name"]] for a, b in found), len(found)


def run_aggregate():
    with open(DATA, encoding="utf-8") as fh:
        found = pairs(json.load(fh)["records"])
    undecided = [(a, b) for a, b in found if a["beta_diketonate"] == b["beta_diketonate"]]
    geoms, energies = _structures(), {}
    energies[JUDGED] = {k: r["e_ev"] for k, r in geoms.items()}
    omol = {r["key"]: r for r in _read("energies")}
    if omol:
        assert all(omol[k]["geometry"] == mlip.geometry_hash([r["syms"], r["pos"]]) for k, r in geoms.items()), "rerun --mode energies"
        energies.update({m: {k: r[m] for k, r in omol.items()} for m in OMOL})
    outcome = {r["name"]: r["outcome"] for p in found for r in p}
    out, summary = [], {}
    for name in COMPOUNDS:
        rec = {"name": name, "metal": COMPOUNDS[name][0], "outcome": outcome[name], "d_mo_ang": geoms.get(f"{name} + H2O", {}).get("d_mo_ang")}
        for model, e in energies.items():
            t = terms(e, name)
            rec[model] = {**{k: round(v, 1) for k, v in t.items() if k != "exchange_per_ligand"},
                          "exchange_per_ligand": {k: round(v, 1) for k, v in t["exchange_per_ligand"].items()}}
        out.append(rec)
    for model, e in energies.items():
        t = {name: terms(e, name) for name in COMPOUNDS}
        for q in ("exchange", "binding", "complete"):
            v = {n: x[q] for n, x in t.items()}
            per_metal = {m: "%d/%d" % score(v, [p for p in found if p[0]["metal"] == m]) for m in sorted({a["metal"] for a, _ in found})}
            summary[f"{model}, {q}"] = {"right": score(v, found), "right_undecided_by_rule": score(v, undecided), "per_metal": per_metal}
    s = summary[f"{JUDGED}, exchange"]
    verdict = {"1": s["right"][0] >= SHARE * s["right"][1], "2": s["right_undecided_by_rule"][0] >= SHARE * s["right_undecided_by_rule"][1]}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Energies (kcal/mol) of the reaction with one water molecule in the gas phase. Definitions and "
                                               "criteria: docstring of the script.", "script": "scripts/benchmark/run_water_hydrolysis.py"},
                   "criteria_met": verdict, "summary": summary, "records": out}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    for r in out:
        print(f"{r['name']:20s} {r['outcome']:4s}", "  ".join(f"{m}: {r[m]['exchange']:6.1f} {r[m]['binding']:6.1f} {r[m]['complete']:6.1f}" for m in energies))
    for k, v in summary.items():
        print(k, v)
    print("criteria met:", verdict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "adducts", "energies", "aggregate"], required=True)
    {"relax": run_relax, "adducts": run_adducts, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
