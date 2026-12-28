"""Energy to take one molecule out of the condensed phase, from clusters (docs/physics_filter_ideas.md, item 16): convergence trial

The enthalpy of vaporization or sublimation sets the temperature at which a precursor reaches a vapor pressure. Here it is taken
from the energy per molecule of clusters of N molecules, e(N) = E(1) - E(N)/N, extrapolated to the bulk with the surface term:
e(N) = e_bulk - a N^(-1/3). This first step only asks whether e_bulk converges for four small molecules.

  clusters  random packing, relaxation, Langevin MD cooled from 250 to 50 K, relaxation (SevenNet + D3); N_SEEDS packings per size.
            A weak pull to the center gathers the molecules at first; it is off from the middle of the MD on
  orb       the same clusters relaxed with ORB-v3-omol
  mace      MACE-OMol single points on the ORB structures (CPU: forces of these clusters do not fit in the GPU memory)
  aggregate

SevenNet is trained on PBE, which has no dispersion, so D3(BJ) is added; the data behind ORB and MACE (omega-B97M-V) includes it.
A second estimate comes from the CORE innermost molecules of a cluster: half of the energy that binds each to the others. It misses
what lies outside the cluster, so it is reported but not judged.
Enthalpy: dH = e_bulk - 2RT (classical: six intermolecular vibrations become free translation and rotation, plus pV).

Criterion fixed before the run (2026-12-27), for each molecule and model:
  1  standard error of e_bulk from the scatter of the packings at most TOL
  2  leaving out the smallest size moves e_bulk by at most TOL
TOL is half of the 2 kcal/mol allowed for the mean error of dH in the full test. The method goes on to all compounds with a model that
passes both for all four molecules. The comparison with the measured dH is printed but is no part of this verdict: four molecules are
too few. Criteria of the full test (agreed 2026-12-27): mean error of dH at most 2 kcal/mol; rank correlation of the 1 Torr
temperature at least 0.8 and clearly above that of the molecular weight (0.60).

    python scripts/benchmark/run_vaporization.py --mode clusters                    # main env, GPU, 1 process
    .venv_mace_orb/Scripts/python scripts/benchmark/run_vaporization.py --mode orb   # GPU
    .venv_mace_orb/Scripts/python scripts/benchmark/run_vaporization.py --mode mace  # CPU
    python scripts/benchmark/run_vaporization.py --mode aggregate
Output: database/mlip/<tag>/derived/vaporization_convergence.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402

REFERENCE = os.path.join(mlip.PROJECT_ROOT, "database", "external", "vaporization_reference.json")
OUT_PATH = mlip.derived_path("vaporization_convergence.json")
CKPT = {m: mlip.data_path(f"_vaporization_{m}_ckpt.jsonl") for m in ("clusters", "orb", "mace")}
SIZES = {"TiCl4": (8, 16, 32, 64), "Ni(CO)4": (8, 16, 32, 64), "Cr(CO)6": (8, 16, 32), "GeMe4": (8, 16, 32)}  # up to about 550 atoms (4 GB)
N_SEEDS, CORE, FMAX = 3, 4, 0.03
T_START, T_END, MD_STAGES, MD_STEPS = 250.0, 50.0, 10, 150  # K, K, stages, steps per stage
PULL = 0.005  # eV/A^2 per molecule
TOL = 1.0  # kcal/mol
KCAL, R_KCAL = 23.060548, 1.987204e-3
PBE_D3BJ = {"a1": 0.4289, "a2": 4.4407, "s8": 0.7875}  # Bohr for a2
D3_CUTOFF = 20.0  # A, periodic boxes only; the rest is 0.04 kcal/mol per molecule in liquid TiCl4


def d3_parameters(device):
    """Reference data of D3 as shipped with SevenNet (its own D3 code needs a compiler and gave NaN on Windows)."""
    import sevenn
    import torch
    from nvalchemiops.torch.interactions.dispersion import D3Parameters

    folder = os.path.join(os.path.dirname(sevenn.__file__), "pair_e3gnn")
    with open(os.path.join(folder, "pair_d3_for_ase.cu"), encoding="utf-8") as fh:
        code = fh.read()
    with open(os.path.join(folder, "pair_d3_pars.h"), encoding="utf-8") as fh:
        rows = re.findall(r"\{([^{}]*)\}", fh.read().split("C6AB_TABLE")[1])
    table = np.array([[float(x) for x in r.split(",")] for r in rows])
    (a, b), (i, j) = ((table[:, 1:3].astype(int) - 1) % 100 + 1).T, ((table[:, 1:3].astype(int) - 1) // 100).T
    c6, cn = np.zeros((95, 95, 5, 5)), np.full((95, 95, 5, 5), -1.0)
    c6[a, b, i, j] = c6[b, a, j, i] = table[:, 0]
    cn[a, b, i, j], cn[b, a, j, i] = table[:, 3], table[:, 4]

    def column(name):
        return np.array([0.0] + [float(x) for x in re.search(name + r"\[94\] = \{(.*?)\}", code, re.S)[1].split(",")])

    return D3Parameters(**{k: torch.tensor(v, dtype=torch.float32, device=device)
                           for k, v in (("rcov", column("rcov_ref")), ("r4r2", column("r2r4_ref")), ("c6ab", c6), ("cn_ref", cn))})


def d3_calculator(device="cuda"):
    """ASE calculator of the two-body D3(BJ) dispersion for PBE: all pairs of a molecule or cluster, pairs within D3_CUTOFF of a periodic box."""
    import torch
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Bohr, Hartree
    from nvalchemiops.torch.interactions.dispersion import dftd3
    from nvalchemiops.torch.neighbors import neighbor_list

    class D3(Calculator):
        implemented_properties = ["energy", "forces", "stress"]
        params, cutoff = d3_parameters(device), D3_CUTOFF

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if atoms.pbc.all():
                return self.periodic(atoms)
            n = len(atoms)
            pairs = torch.arange(n, dtype=torch.int32, device=device).repeat(n, 1)
            pairs = pairs[~torch.eye(n, dtype=torch.bool, device=device)].view(n, n - 1)
            e, f, _ = dftd3(torch.tensor(atoms.positions / Bohr, device=device), torch.tensor(atoms.numbers, dtype=torch.int32, device=device),
                            d3_params=self.params, neighbor_matrix=pairs, **PBE_D3BJ)
            self.results = {"energy": float(e) * Hartree, "forces": f.double().cpu().numpy() * Hartree / Bohr}

        def periodic(self, atoms):
            pos = torch.tensor(atoms.positions / Bohr, dtype=torch.float32, device=device)
            cell = torch.tensor(atoms.cell.array / Bohr, dtype=torch.float32, device=device)[None]
            pairs, ptr, shifts = neighbor_list(pos, self.cutoff / Bohr, cell=cell, pbc=torch.ones((1, 3), dtype=torch.bool, device=device),
                                               return_neighbor_list=True, method="cell_list")
            e, f, _, virial = dftd3(pos, torch.tensor(atoms.numbers, dtype=torch.int32, device=device), d3_params=self.params, cell=cell,
                                    neighbor_list=pairs, neighbor_ptr=ptr, unit_shifts=shifts, compute_virial=True, **PBE_D3BJ)
            stress = -virial[0].double().cpu().numpy() * Hartree / atoms.get_volume()
            self.results = {"energy": float(e) * Hartree, "forces": f.double().cpu().numpy() * Hartree / Bohr,
                            "stress": stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]}

    return D3()


def reference():
    with open(REFERENCE, encoding="utf-8") as fh:
        return {r["name"]: r for r in json.load(fh)["records"]}


def pack(pos, n, seed, gap=2.8):
    """n copies of a molecule at random places and orientations in a sphere, atoms of different molecules at least gap apart."""
    from scipy.spatial.transform import Rotation

    rng, pos = np.random.default_rng(seed), pos - pos.mean(0)
    radius = (np.linalg.norm(pos, axis=1).max() + 1.5) * n ** (1 / 3)
    placed, tries = [], 0
    while len(placed) < n:
        v = rng.normal(size=3)
        new = pos @ Rotation.random(random_state=rng).as_matrix().T + v / np.linalg.norm(v) * radius * rng.random() ** (1 / 3)
        if all(np.linalg.norm(new[:, None] - p[None], axis=-1).min() > gap for p in placed):
            placed.append(new)
        tries += 1
        if tries % 2000 == 0:
            radius *= 1.03
    return np.concatenate(placed)


def problems(syms, pos, mono, n, factor=1.3):
    """Broken molecules (a bond of the free molecule, up to factor times the sum of the covalent radii, changed by over 0.3 A) and molecules without a contact below 5 A."""
    from ase.data import atomic_numbers, covalent_radii

    m, r = len(mono), np.array([covalent_radii[atomic_numbers[s]] for s in syms[: len(mono)]])
    d0 = np.linalg.norm(mono[:, None] - mono[None], axis=-1)
    bond = (d0 < factor * (r[:, None] + r[None])) & (d0 > 0)
    mols = pos.reshape(n, m, 3)
    broken = sum(bool(np.abs(np.linalg.norm(x[:, None] - x[None], axis=-1) - d0)[bond].max() > 0.3) for x in mols)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    who = np.repeat(np.arange(n), m)
    d[who[:, None] == who[None]] = np.inf
    return {"broken": broken, "detached": int((d.min(1).reshape(n, m).min(1) > 5.0).sum())}


class Pull:
    """ASE constraint: harmonic force of k per atom toward the center of the cluster."""

    def __init__(self, k):
        self.k = k

    def adjust_forces(self, atoms, forces):
        forces -= self.k * (atoms.positions - atoms.positions.mean(0))

    def adjust_positions(self, atoms, new):
        pass

    def adjust_momenta(self, atoms, momenta):
        pass

    def get_removed_dof(self, atoms):
        return 0


def _atoms(syms, pos, calc):
    from ase import Atoms

    at = Atoms(syms, positions=pos, cell=[100.0] * 3, pbc=False, info={"charge": 0, "spin": 1})
    at.calc = calc
    return at


def _relax(at, steps=800):
    from ase.optimize import LBFGS

    opt = LBFGS(at, logfile=None)
    opt.run(fmax=FMAX, steps=steps)
    return float(at.get_potential_energy()), round(float(np.linalg.norm(at.get_forces(), axis=1).max()), 4)


def core_energy(syms, pos, n, calc, e_cluster, e_mono):
    """Mean over the CORE innermost molecules of half the energy that binds the molecule to the others, minus its deformation (eV)."""
    m = len(pos) // n
    com = pos.reshape(n, m, 3).mean(1)
    out = []
    for k in np.argsort(np.linalg.norm(com - com.mean(0), axis=1))[:CORE]:
        own = np.arange(k * m, (k + 1) * m)
        rest = np.setdiff1d(np.arange(n * m), own)
        e_own = _atoms(syms[:m], pos[own], calc).get_potential_energy()
        e_rest = _atoms([syms[i] for i in rest], pos[rest], calc).get_potential_energy()
        out.append((e_own + e_rest - e_cluster) / 2 - (e_own - e_mono))
    return float(np.mean(out))


def _anneal(at, seed):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(at, temperature_K=T_START, rng=rng)
    dt = 1.0 if "H" in at.get_chemical_symbols() else 2.0
    dyn = Langevin(at, dt * units.fs, temperature_K=T_START, friction=0.02 / units.fs, rng=rng)
    for k, t in enumerate(np.linspace(T_START, T_END, MD_STAGES)):
        if k == MD_STAGES // 2:
            at.set_constraint()
        dyn.set_temperature(temperature_K=t)
        dyn.run(MD_STEPS)


def _read(mode):
    if not os.path.exists(CKPT[mode]):
        return []
    with open(CKPT[mode], encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write(mode, rec):
    with open(CKPT[mode], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(rec["name"], rec["n"], rec["seed"], *(f"{k} {rec[k]}" for k in ("fmax", "broken", "detached", "s") if k in rec), flush=True)


def _row(name, n, seed, syms, at, mono, calc, e_mono, t0):
    e, fmax = _relax(at)
    pos = at.get_positions()
    return {"name": name, "n": n, "seed": seed, "syms": syms, "pos": np.round(pos, 4).tolist(), "e_ev": e, "fmax": fmax,
            "core_ev": core_energy(syms, pos, n, calc, e, e_mono), **problems(syms, pos, mono, n), "s": round(time.time() - t0)}


def run_clusters():
    import torch
    from ase.calculators.mixing import SumCalculator

    import run_ligand_redistribution as rl

    torch.cuda.set_per_process_memory_fraction(0.55)
    calc, smiles = SumCalculator([mlip.make_calculator(), d3_calculator()]), {k: v["smiles"] for k, v in reference().items()}
    done = {(r["name"], r["n"], r["seed"]) for r in _read("clusters")}
    for name in SIZES:
        if (name, 1, 0) not in done:
            best = None
            for seed in range(1, N_SEEDS + 1):
                syms, pos = rl._embed(smiles[name], seed)
                at = _atoms(syms, pos, calc)
                e, fmax = _relax(at)
                if best is None or e < best["e_ev"]:
                    best = {"name": name, "n": 1, "seed": 0, "syms": list(syms), "pos": at.get_positions().tolist(), "e_ev": e, "fmax": fmax}
            _write("clusters", best)
    monos = {r["name"]: r for r in _read("clusters") if r["n"] == 1}
    jobs = [(name, n, s) for n in sorted({n for v in SIZES.values() for n in v}) for name in SIZES if n in SIZES[name] for s in range(1, N_SEEDS + 1)]
    for name, n, seed in jobs:
        if (name, n, seed) in done:
            continue
        t0, m = time.time(), monos[name]
        mono, syms = np.array(m["pos"]), m["syms"] * n
        at = _atoms(syms, pack(mono, n, seed), calc)
        at.set_constraint(Pull(PULL / len(mono)))
        _relax(at, steps=200)
        _anneal(at, seed)
        _write("clusters", _row(name, n, seed, syms, at, mono, calc, m["e_ev"], t0))
        torch.cuda.empty_cache()


def run_orb():
    import torch

    torch.cuda.set_per_process_memory_fraction(0.55)
    calc = mlip.make_omol_calculator("ORB-v3-omol")
    done, monos = {(r["name"], r["n"], r["seed"]) for r in _read("orb")}, {r["name"]: r for r in _read("orb") if r["n"] == 1}
    for r in sorted(_read("clusters"), key=lambda r: r["n"]):
        if (r["name"], r["n"], r["seed"]) in done:
            continue
        t0, at = time.time(), _atoms(r["syms"], r["pos"], calc)
        if r["n"] == 1:
            e, fmax = _relax(at)
            monos[r["name"]] = rec = {**r, "pos": at.get_positions().tolist(), "e_ev": e, "fmax": fmax}
        else:
            m = monos[r["name"]]
            rec = _row(r["name"], r["n"], r["seed"], r["syms"], at, np.array(m["pos"]), calc, m["e_ev"], t0)
        _write("orb", rec)
        torch.cuda.empty_cache()


def run_mace():
    calc = mlip.OmolSinglePoint("MACE-OMol")
    done = {(r["name"], r["n"], r["seed"]) for r in _read("mace")}
    for r in sorted(_read("orb"), key=lambda r: len(r["syms"])):
        if (r["name"], r["n"], r["seed"]) not in done:
            t0 = time.time()
            e = calc._energy(_atoms(r["syms"], r["pos"], None), "cpu")
            _write("mace", {"name": r["name"], "n": r["n"], "seed": r["seed"], "e_ev": e, "s": round(time.time() - t0)})


def extrapolate(n, e):
    """(e_bulk, its standard error, slope a) of e = e_bulk - a n^(-1/3), least squares over all packings."""
    x = np.column_stack([np.ones(len(n)), -np.asarray(n, float) ** (-1 / 3)])
    coef, *_ = np.linalg.lstsq(x, np.asarray(e, float), rcond=None)
    var = np.sum((e - x @ coef) ** 2) / (len(n) - 2)
    return float(coef[0]), float(np.sqrt(var * np.linalg.inv(x.T @ x)[0, 0])), float(coef[1])


def run_aggregate():
    ref, out = reference(), []
    for mode, model in (("clusters", mlip.label() + " + D3"), ("orb", "ORB-v3-omol"), ("mace", "MACE-OMol")):
        recs = _read(mode)
        for name in SIZES:
            mine = [r for r in recs if r["name"] == name]
            e1 = next((r["e_ev"] for r in mine if r["n"] == 1), None)
            cl = [r for r in mine if r["n"] > 1 and not r.get("broken") and not r.get("detached")]
            if len({r["n"] for r in cl}) < 3:
                continue
            n, e = np.array([r["n"] for r in cl]), np.array([(e1 - r["e_ev"] / r["n"]) * KCAL for r in cl])
            bulk, se, slope = extrapolate(n, e)
            without = extrapolate(n[n > n.min()], e[n > n.min()])[0]
            rt2 = 2 * R_KCAL * ref[name]["dh_t_k"]
            row = {"name": name, "model": model, "n_left_out": len(mine) - 1 - len(cl),
                   "e_per_molecule": {int(k): [round(float(e[n == k].mean()), 2), round(float(e[n == k].std(ddof=1)), 2) if (n == k).sum() > 1 else None] for k in np.unique(n)},
                   "e_bulk": round(bulk, 2), "se": round(se, 2), "shift_without_smallest": round(without - bulk, 2),
                   "converged": bool(se <= TOL and abs(without - bulk) <= TOL), "dh": round(bulk - rt2, 1), "dh_measured": round(ref[name]["dh_kj"] / 4.184, 1)}
            if mode != "mace":
                row["core"] = {int(k): round(KCAL * float(np.mean([r["core_ev"] for r in cl if r["n"] == k])), 2) for k in np.unique(n)}
            out.append(row)
            print(json.dumps(row))
    passed = [m for m in dict.fromkeys(r["model"] for r in out) if sum(r["converged"] for r in out if r["model"] == m) == len(SIZES)]
    print("converged for all molecules:", passed)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Energy per molecule of clusters and its bulk limit, kcal/mol (mean and SD over packings).", "tol": TOL,
                                "models_passed": passed, "script": "scripts/benchmark/run_vaporization.py"}, "records": out}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["clusters", "orb", "mace", "aggregate"], required=True)
    {"clusters": run_clusters, "orb": run_orb, "mace": run_mace, "aggregate": run_aggregate}[ap.parse_args().mode]()
