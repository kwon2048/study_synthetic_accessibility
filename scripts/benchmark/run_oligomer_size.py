"""How many formula units does a precursor have in the gas, and does it stop growing? (docs/physics_filter_ideas.md, item 3)

First test on alkali metal alkoxides, silanolate and amides MX, where the size is known (Madadi 2021,
10.1021/acsami.1c17519): MOtBu are clusters in the solid and the gas, 6 for Li and Na, 4 for K; M-HMDS, solid / gas:
Li 3 / 2, Na polymer / 1, K 2 / unknown; KOSiMe3 is a tetramer in the crystal (Pauer and Sheldrick 1993).
In ALD LiOtBu, NaOtBu, KOtBu and Li-HMDS work; Na-HMDS, K-HMDS and KOSiMe3 decompose instead of subliming.

  structures   (MX)n built from a core of alternating M and X: rings (n = 2, 3, 4, 6) and, if X has one substituent, stacks of
               rings: cubane (4), prisms (6, 8) and three layers (9). N_SEEDS starts each. Crystals are not computed.
  energies     SevenNet relaxation (fmax 0.02), MACE-OMol and ORB single points on every structure
  free energy  ideal gas at T_K and P_PA per metal, harmonic SevenNet frequencies of the lowest structure of each size

Criteria fixed before the run (median of the three models):
  (1) the size with the lowest free energy per metal is the reported one for at least 4 of LiOtBu 6, NaOtBu 6 or 9 (the crystal
      has both), KOtBu 4, KOSiMe3 4, Li-HMDS 2. Na-HMDS (monomer in the gas) is reported without a criterion: the
      pressure of that experiment is not known here.
  (2) the rule "open-ended: the largest size computed is within 1 kcal/mol per metal (Delta E) of the best size" catches at least
      2 of the 3 failures and none of the 4 working compounds.
Expected before the run: KOSiMe3 has the same tetramer as KOtBu, so (2) should miss it.

    python scripts/benchmark/run_oligomer_size.py --mode relax                            # main env, GPU, 2 workers
    python scripts/benchmark/run_oligomer_size.py --mode hessian                          # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_oligomer_size.py --mode energies  # MACE-OMol, ORB
    python scripts/benchmark/run_oligomer_size.py --mode aggregate
Output: database/mlip/<tag>/derived/oligomer_size.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from ase.data import atomic_numbers, covalent_radii

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
import run_ligand_redistribution as rl  # noqa: E402

OUT_PATH = mlip.derived_path("oligomer_size.json")
GEOM_CKPT = mlip.data_path("_oligomer_size_ckpt.jsonl")
FREQ_CKPT = mlip.data_path("_oligomer_size_freq_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_oligomer_size_energy_ckpt.jsonl")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
N_SEEDS = 4
N_DRAWS = 200
T_KELVIN, P_PA = 423.15, 133.322  # 150 C (the sublimation temperatures of MOtBu are 110 to 150 C), 1 Torr
OPEN_ENDED_KCAL = 1.0
TBUO, TMSO, HMDS = "CC(C)(C)O", "C[Si](C)(C)O", "C[Si](C)(C)N[Si](C)(C)C"
COMPOUNDS = {  # name: (metal, HX, anion donor, reported gas size, ALD outcome)
    "LiOtBu": ("Li", TBUO, "O", (6,), "work"),
    "NaOtBu": ("Na", TBUO, "O", (6, 9), "work"),
    "KOtBu": ("K", TBUO, "O", (4,), "work"),
    "KOSiMe3": ("K", TMSO, "O", (4,), "fail"),
    "LiN(SiMe3)2": ("Li", HMDS, "N", (2,), "work"),
    "NaN(SiMe3)2": ("Na", HMDS, "N", None, "fail"),
    "KN(SiMe3)2": ("K", HMDS, "N", None, "fail"),
}
CORES = {"mono": (1, 1), "ring2": (2, 1), "ring3": (3, 1), "ring4": (4, 1), "ring6": (6, 1),  # name: (units per ring, layers)
         "cubane": (2, 2), "prism6": (3, 2), "prism8": (4, 2), "stack9": (3, 3)}


def cores(donor):
    """A donor with two substituents (amide) has room for two metals only: rings."""
    return [c for c, (_, layers) in CORES.items() if layers == 1 or donor == "O"]


def size(core):
    return CORES[core][0] * CORES[core][1]


def core_positions(core, d):
    """(metal positions, donor positions, outward unit vectors at the donors); neighbours at distance ``d`` (A)."""
    m, layers = CORES[core]
    if core == "mono":
        return np.zeros((1, 3)), np.array([[d, 0, 0]]), np.array([[1.0, 0, 0]])
    ang = np.pi * np.arange(2 * m) / m
    ring = d / (2 * np.sin(np.pi / (2 * m))) * np.stack([np.cos(ang), np.sin(ang), 0 * ang], axis=1)
    metals, donors = [], []
    for k in range(layers):
        z = np.array([0, 0, (k - (layers - 1) / 2) * d])
        metals += list(ring[k % 2::2] + z)  # the next layer has M above X
        donors += list(ring[(k + 1) % 2::2] + z)
    donors = np.array(donors)
    return np.array(metals), donors, donors / np.linalg.norm(donors, axis=1)[:, None]


def ligand(hx, donor, seed):
    """(symbols, positions) of the anion: donor first at the origin, its substituents towards +x; two substituents in the xz plane."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(hx))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    x = next(a for a in mol.GetAtoms() if a.GetSymbol() == donor)
    subs = [b.GetIdx() for b in x.GetNeighbors() if b.GetAtomicNum() > 1]
    keep = [x.GetIdx()] + [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != x.GetIdx() and x.GetIdx() not in
                           ([n.GetIdx() for n in a.GetNeighbors()] if a.GetAtomicNum() == 1 else [])]
    pos = mol.GetConformer().GetPositions()
    pos -= pos[x.GetIdx()]
    ex = pos[subs].mean(axis=0)
    ex /= np.linalg.norm(ex)
    ez = pos[subs[0]] - pos[subs[-1]] if len(subs) == 2 else np.random.default_rng(seed).normal(size=3)
    ez -= (ez @ ex) * ex
    ez /= np.linalg.norm(ez)
    frame = np.stack([ex, np.cross(ez, ex), ez])
    return [mol.GetAtomWithIdx(i).GetSymbol() for i in keep], (pos @ frame.T)[keep]


def build(metal, hx, donor, core, seed):
    """(symbols, positions) of (MX)n: first the n metals, then the ligands; of N_DRAWS random turns the one with the least crowding."""
    d = covalent_radii[atomic_numbers[metal]] + covalent_radii[atomic_numbers[donor]]
    metals, donors, out = core_positions(core, d)
    rng = np.random.default_rng(seed)
    conformers = [ligand(hx, donor, 10 * seed + k) for k in range(5)]
    n_atoms = len(conformers[0][0])
    owner = np.concatenate([-1 - np.arange(len(metals)), np.repeat(np.arange(len(donors)), n_atoms)])
    other = owner[:, None] != owner
    best = (-1.0, None)
    for _ in range(N_DRAWS):
        pos = [metals]
        for x, ex in zip(donors, out):
            p = conformers[rng.integers(len(conformers))][1]
            ez = np.array([0, 0, 1.0]) if donor == "N" else rng.normal(size=3)  # amide: SiMe3 above and below the ring
            ez -= (ez @ ex) * ex
            ez /= np.linalg.norm(ez)
            tilt = rng.normal(scale=0.3)  # rad, about the outward axis
            ez = np.cos(tilt) * ez + np.sin(tilt) * np.cross(ex, ez)
            pos.append(p @ np.stack([ex, np.cross(ez, ex), ez]) + x)
        pos = np.concatenate(pos)
        gap = np.linalg.norm(pos[:, None] - pos, axis=-1)[other].min() if len(donors) > 1 else 9.0
        if gap > best[0]:
            best = (gap, pos)
    return [metal] * len(metals) + conformers[0][0] * len(donors), best[1]


def contacts(syms, pos, n, donor):
    """(sorted number of metals at each donor, True if the metals and donors form one cluster)."""
    from scipy.sparse.csgraph import connected_components

    x = [i for i, s in enumerate(syms) if s == donor]
    d = np.linalg.norm(pos[:n, None] - pos[x], axis=-1)
    near = d < 1.25 * (covalent_radii[atomic_numbers[syms[0]]] + covalent_radii[atomic_numbers[donor]])
    adj = np.block([[np.zeros((n, n)), near], [near.T, np.zeros((n, n))]])
    return sorted(near.sum(axis=0).tolist()), connected_components(adj, directed=False)[0] == 1


def _relax_one(name, core, seed):
    from dimer_search_v2 import relax

    metal, hx, donor = COMPOUNDS[name][:3]
    syms, pos = build(metal, hx, donor, core, seed)
    res = relax(syms, pos, rl._CALC, steps=800, fmax=0.02)
    if res is None:
        return {"name": name, "core": core, "seed": seed, "ok": False}
    e, x, _, fmax = res
    cn, whole = contacts(syms, x, size(core), donor)
    return {"name": name, "core": core, "seed": seed, "n": size(core), "syms": syms, "pos": np.round(x, 4).tolist(), "e_ev": e,
            "fmax": round(fmax, 4), "metals_per_donor": cn, "ok": bool(whole)}


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _pool(fn, jobs, path):
    with ProcessPoolExecutor(WORKERS, initializer=rl._init_worker, initargs=(WORKERS,)) as pool, open(path, "a", encoding="utf-8") as fh:
        futs = [pool.submit(fn, *j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), start=1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 20 == 0 or k == len(futs):
                print(f"{k}/{len(futs)}", flush=True)


def run_relax():
    done = {(r["name"], r["core"], r["seed"]) for r in _read(GEOM_CKPT)}
    jobs = [(name, core, seed) for name, c in COMPOUNDS.items() for core in cores(c[2]) for seed in range(1, N_SEEDS + 1)]
    _pool(_relax_one, sorted((j for j in jobs if j not in done), key=lambda j: size(j[1])), GEOM_CKPT)


def lowest(recs):
    """{(name, n): record of the lowest SevenNet energy}."""
    best = {}
    for r in recs:
        if r["ok"] and (k := (r["name"], r["n"])) not in best or r["ok"] and r["e_ev"] < best[k]["e_ev"]:
            best[k] = r
    return best


def _freq_one(rec):
    from ase import Atoms

    from run_neutral_ligand_loss import frequencies, hessian

    at = Atoms(rec["syms"], positions=rec["pos"], cell=[60.0] * 3, pbc=False)
    at.center()
    at.calc = rl._CALC
    return {"name": rec["name"], "n": rec["n"], "core": rec["core"], "seed": rec["seed"],
            "freqs_cm": frequencies(hessian(at), rec["syms"], rec["pos"]).round(2).tolist()}


def run_hessian():
    done = {(r["name"], r["core"], r["seed"]) for r in _read(FREQ_CKPT)}
    todo = [r for r in lowest(_read(GEOM_CKPT)).values() if (r["name"], r["core"], r["seed"]) not in done]
    _pool(_freq_one, [(r,) for r in sorted(todo, key=lambda r: r["n"])], FREQ_CKPT)


def run_energies():
    from ase import Atoms

    recs = [r for r in _read(GEOM_CKPT) if r["ok"]]
    out = [{k: r[k] for k in ("name", "n", "core", "seed")} for r in recs]
    for model in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(model)
        for r, o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1)
            o[model] = float(calc.get_potential_energy(at))
    with open(ENERGY_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def verdict(per_metal_de, per_metal_dg):
    """{n: kcal/mol per metal relative to the monomer} -> (size of lowest G, open-ended?)."""
    largest = max(per_metal_de)
    return min(per_metal_dg, key=per_metal_dg.get), per_metal_de[largest] - min(per_metal_de.values()) <= OPEN_ENDED_KCAL


def run_aggregate():
    from run_neutral_ligand_loss import thermal_terms

    geoms = _read(GEOM_CKPT)
    low = lowest(geoms)
    freqs = {(r["name"], r["n"], r["core"], r["seed"]): r["freqs_cm"] for r in _read(FREQ_CKPT)}
    e = {mlip.label(): {}, **{m: {} for m in rl.OMOL_MODELS}}
    for r in geoms:
        if r["ok"]:
            k = (r["name"], r["n"])
            e[mlip.label()][k] = min(e[mlip.label()].get(k, np.inf), r["e_ev"])
    for r in _read(ENERGY_CKPT):
        for m in rl.OMOL_MODELS:
            k = (r["name"], r["n"])
            e[m][k] = min(e[m].get(k, np.inf), r[m])
    r_kcal = 1.987204e-3
    out, hit = [], {"size": 0, "caught": 0, "false": 0}
    for name, (_, _, _, reported, outcome) in COMPOUNDS.items():
        sizes = sorted(n for nm, n in low if nm == name)
        g = {}
        for n in sizes:
            b = low[(name, n)]
            h, s = thermal_terms({"symbols": b["syms"], "pos": b["pos"]}, np.array(freqs[(name, n, b["core"], b["seed"])]), T_KELVIN)
            g[n] = h - T_KELVIN * s + r_kcal * T_KELVIN * np.log(P_PA / 1.0e5)
        de = {m: {n: (x[(name, n)] / n - x[(name, 1)]) * rl.EV_TO_KCAL for n in sizes} for m, x in e.items()}
        med = {n: float(np.median([v[n] for v in de.values()])) for n in sizes}
        dg = {n: med[n] + g[n] / n - g[1] for n in sizes}
        best, open_ended = verdict(med, dg)
        out.append({"name": name, "outcome": outcome, "reported_gas_size": reported, "size": best, "open_ended": open_ended,
                    "structure": {n: low[(name, n)]["core"] for n in sizes},
                    "delta_e_per_metal_kcal_mol": {m: {n: round(v, 2) for n, v in x.items()} for m, x in de.items()},
                    "delta_e_median": {n: round(v, 2) for n, v in med.items()}, "delta_g_per_metal": {n: round(v, 2) for n, v in dg.items()}})
        hit["size"] += bool(reported) and best in reported
        hit["caught" if outcome == "fail" else "false"] += open_ended
        print(f"{name:12s} {outcome:4s} reported {reported} size {best} open-ended {open_ended}\n    dE/M {out[-1]['delta_e_median']}\n"
              f"    dG/M {out[-1]['delta_g_per_metal']}")
    print(f"(1) reported size found {hit['size']}/5; (2) failures caught {hit['caught']}/3, false alarms {hit['false']}/4")
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Energy of (MX)n per metal relative to the monomer, kcal/mol.", "temperature_k": T_KELVIN,
                                "pressure_pa": P_PA, "script": "scripts/benchmark/run_oligomer_size.py"}, "records": out}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "hessian", "energies", "aggregate"], required=True)
    {"relax": run_relax, "hessian": run_hessian, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
