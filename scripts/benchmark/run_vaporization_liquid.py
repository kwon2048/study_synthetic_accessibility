"""Enthalpy of vaporization from MD of a periodic liquid box (docs/physics_filter_ideas.md, item 16): trial with 3 liquids

The clusters of run_vaporization.py had to be extrapolated to the bulk, and those of GeMe4 stayed loose. A periodic box has no surface.
MD at the temperature of the measurement also includes the thermal motion that the clusters at 0 K left out.

  liquid  N molecules, SevenNet + D3, constant temperature and pressure (Langevin). Random orientations on the sites of a loose lattice;
          HOT_PS at T + 100 K and 0.1 GPa to mix and compress, EQUIL_PS at T and 1 bar, then PROD_PS of production.
          The density is a result, not an input
  gas     N_GAS molecules 40 A apart at the same T, constant volume
  dH = <U_gas> - <U_liquid> + RT per molecule, U the potential energy: the kinetic energies are equal in classical MD, and the volume
  of the liquid is negligible. H atoms weigh 4 u in both, so that 2 fs steps are stable; classical averages of U do not depend on masses.

Criterion fixed before the run (2026-12-28; the limits are the user's, looser than those of the cluster trial and set after its result):
  0  a run counts if no molecule broke and the two halves of the production differ by at most 1 kcal/mol in U per molecule
  1  size: dH of the two box sizes differs by at most 2 kcal/mol, for each liquid
  2  accuracy: mean absolute error of dH (larger box) against the measured values at most 5 kcal/mol
The method goes on to all compounds if both hold. The rank correlation of the 1 Torr temperature (at least 0.8, clearly above the 0.60 of
the molecular weight) is judged there; three liquids cannot show it. Printed, not judged: density, diffusion of the molecules.
PROD_PS was cut from 15 to 5 on 2026-12-28 after the gas runs and before any liquid result: 5 ps windows of the gas runs (15 ps, kept)
are within 0.2 kcal/mol of their mean.

    python scripts/benchmark/run_vaporization_liquid.py --mode run         # GPU, 1 process, about 3 h
    python scripts/benchmark/run_vaporization_liquid.py --mode aggregate
Output: database/mlip/<tag>/derived/vaporization_liquid.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
import run_vaporization as rv  # noqa: E402

OUT_PATH = mlip.derived_path("vaporization_liquid.json")
CKPT = mlip.data_path("_vaporization_liquid_ckpt.jsonl")
SIZES = {"TiCl4": (32, 64), "Ni(CO)4": (24, 48), "GeMe4": (12, 24)}  # up to about 430 atoms (GPU memory)
N_GAS, GAS_SPACING = 27, 40.0  # molecules, A
DT, SAMPLE = 2.0, 50  # fs, steps between samples
HOT_PS, EQUIL_PS, PROD_PS = 5.0, 5.0, 5.0
T_EXTRA, P_HOT, P_BAR = 100.0, 1000.0, 1.0  # K, bar, bar
HALVES_TOL, SIZE_TOL, ERROR_TOL = 1.0, 2.0, 5.0  # kcal/mol


def lattice(syms, pos, n, seed, spacing=None):
    """n copies of a molecule with random orientations on random sites of a cubic lattice wide enough that none touch."""
    from ase import Atoms
    from scipy.spatial.transform import Rotation

    rng, pos = np.random.default_rng(seed), pos - pos.mean(0)
    a, k = spacing or 2 * (np.linalg.norm(pos, axis=1).max() + 1.2), int(np.ceil(round(n ** (1 / 3), 6)))
    sites = a * np.argwhere(np.ones((k, k, k)))[rng.permutation(k**3)[:n]]
    at = Atoms(list(syms) * n, np.vstack([pos @ Rotation.random(random_state=rng).as_matrix().T + s for s in sites]), cell=[a * k] * 3, pbc=True)
    at.set_masses(np.where(at.numbers == 1, 4.0, at.get_masses()))
    return at


def simulate(at, n, seed, stages):
    """Langevin MD through the stages (ps, temperature, pressure in bar or None); samples of the last one: U per molecule (eV) and volume."""
    from ase import units
    from ase.md.langevinbaoab import LangevinBAOAB
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    rng, u, vol = np.random.default_rng(seed), [], []
    MaxwellBoltzmannDistribution(at, temperature_K=stages[0][1], rng=rng)
    for k, (ps, temp, bar) in enumerate(stages):
        npt = {} if bar is None else {"externalstress": -bar * units.bar, "hydrostatic": True, "P_tau": 1000 * units.fs}
        dyn = LangevinBAOAB(at, DT * units.fs, temperature_K=temp, T_tau=500 * units.fs, rng=rng, **npt)
        if k == len(stages) - 1:
            start = centers(at, n)
            dyn.attach(lambda: (u.append(at.get_potential_energy() / n), vol.append(at.get_volume())), interval=SAMPLE)
        dyn.run(int(round(ps * 1000 / DT)))
    move = centers(at, n) - start
    rms = float(np.sqrt((((move - move.mean(0)) @ at.cell.array) ** 2).sum(1).mean())) if at.pbc.all() else None
    return u[1:], vol[1:], rms


def centers(at, n):
    """Centers of the molecules in fractions of the cell (positions are never wrapped)."""
    return at.cell.scaled_positions(at.positions.reshape(n, -1, 3).mean(1)) if at.pbc.all() else at.positions.reshape(n, -1, 3).mean(1)


def read():
    if not os.path.exists(CKPT):
        return []
    with open(CKPT, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run():
    import torch
    from ase.calculators.mixing import SumCalculator

    torch.cuda.set_per_process_memory_fraction(0.55)
    calc = SumCalculator([mlip.make_calculator(), rv.d3_calculator()])
    ref, monos = rv.reference(), {r["name"]: r for r in rv._read("clusters") if r["n"] == 1}
    done = {(r["name"], r["phase"], r["n"]) for r in read()}
    jobs = [(name, "gas", N_GAS) for name in SIZES] + [(name, "liquid", SIZES[name][i]) for i in (0, 1) for name in SIZES]
    for name, phase, n in jobs:
        if (name, phase, n) in done:
            continue
        t0, t, m = time.time(), ref[name]["dh_t_k"], monos[name]
        mono = np.array(m["pos"])
        at = lattice(m["syms"], mono, n, 1, GAS_SPACING if phase == "gas" else None)
        at.pbc = phase == "liquid"
        at.calc = calc
        stages = [(EQUIL_PS, t, None), (PROD_PS, t, None)] if phase == "gas" else [(HOT_PS, t + T_EXTRA, P_HOT), (EQUIL_PS, t, P_BAR), (PROD_PS, t, P_BAR)]
        u, vol, rms = simulate(at, n, 1, stages)
        rec = {"name": name, "phase": phase, "n": n, "t_k": t, "u_ev": np.round(u, 5).tolist(), "volume": np.round(vol, 1).tolist(), "rms_move": rms,
               "broken": rv.problems(at.get_chemical_symbols(), at.positions, mono, n)["broken"], "pos": np.round(at.positions, 3).tolist(), "cell": at.cell.array.tolist(), "s": round(time.time() - t0)}
        with open(CKPT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(name, phase, n, "s", rec["s"], "broken", rec["broken"], flush=True)
        torch.cuda.empty_cache()


def mean_energy(rec):
    """(mean, standard error from 5 blocks, second half minus first half) of U per molecule, kcal/mol."""
    u = np.array(rec["u_ev"]) * rv.KCAL
    blocks = [b.mean() for b in np.array_split(u, 5)]
    half = len(u) // 2
    return float(u.mean()), float(np.std(blocks, ddof=1) / 5**0.5), float(u[half:].mean() - u[:half].mean())


def judge(rows):
    """Criteria 0 to 2 for rows with name, n, dh, dh_measured, valid."""
    big = [max((r for r in rows if r["name"] == name), key=lambda r: r["n"]) for name in dict.fromkeys(r["name"] for r in rows)]
    size = {b["name"]: round(b["dh"] - min((r for r in rows if r["name"] == b["name"]), key=lambda r: r["n"])["dh"], 2) for b in big}
    error = float(np.mean([abs(b["dh"] - b["dh_measured"]) for b in big]))
    return {"size_difference": size, "mean_abs_error": round(error, 2),
            "passed": all(r["valid"] for r in rows) and max(map(abs, size.values())) <= SIZE_TOL and error <= ERROR_TOL}


def aggregate():
    from ase.data import atomic_masses, atomic_numbers

    ref, recs, rows = rv.reference(), read(), []
    syms = {r["name"]: r["syms"] for r in rv._read("clusters") if r["n"] == 1}
    for name in SIZES:
        gas = next(r for r in recs if r["name"] == name and r["phase"] == "gas")
        ug, sg, hg = mean_energy(gas)
        for r in (r for r in recs if r["name"] == name and r["phase"] == "liquid"):
            ul, sl, hl = mean_energy(r)
            mass = sum(atomic_masses[atomic_numbers[s]] for s in syms[name])
            rows.append({"name": name, "n": r["n"], "t_k": r["t_k"], "dh": round(ug - ul + rv.R_KCAL * r["t_k"], 2), "se": round(float(np.hypot(sg, sl)), 2),
                         "dh_measured": round(ref[name]["dh_kj"] / 4.184, 2), "half_shift_liquid": round(hl, 2), "half_shift_gas": round(hg, 2),
                         "broken": r["broken"] + gas["broken"], "density_g_cm3": round(mass * r["n"] / float(np.mean(r["volume"])) * 1.66054, 3),
                         "rms_move_A": round(r["rms_move"], 1), "valid": not r["broken"] + gas["broken"] and max(abs(hl), abs(hg)) <= HALVES_TOL})
            print(json.dumps(rows[-1]))
    verdict = judge(rows)
    print(json.dumps(verdict))
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Enthalpy of vaporization from MD of periodic liquid boxes, kcal/mol.", "model": mlip.label() + " + D3",
                                "limits": {"halves": HALVES_TOL, "size": SIZE_TOL, "mean_abs_error": ERROR_TOL}, "verdict": verdict,
                                "script": "scripts/benchmark/run_vaporization_liquid.py"}, "records": rows}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["run", "aggregate"], required=True)
    {"run": run, "aggregate": aggregate}[ap.parse_args().mode]()
