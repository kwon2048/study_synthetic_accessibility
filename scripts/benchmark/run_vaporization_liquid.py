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

Second step, the 12 liquids with a measured enthalpy and a measured temperature of 1 Torr (modes monomers, liquids, rank). One box of about
400 atoms each, 7 to 64 molecules. Temperature: T = dH / S with the mean measured entropy dH/T of the other 11 liquids.
Criterion fixed before the run (2026-12-28):
  1  mean absolute error of dH at most 5 kcal/mol
  2  rank correlation of T with the measured temperature at least 0.8 and at least 0.1 above that of the molecular weight, which is 0.71 for
     these 12 (0.60 for all 17). The number of atoms (0.77) is printed too
A run with halves that differ by more than 1 kcal/mol is continued, not dropped. Gas: E_min + (3N - 6)/2 RT; the FLEXIBLE molecules also get
2 + 2 ps of MD, which replaces the formula if the two differ by more than 1 kcal/mol and by more than 2 standard errors.
Result: mean error 2.7; rank correlation 0.811 or 0.818, depending on the 5 ps window of the TEMAH box, which is still unsettled after three
continuations. The user then (2026-12-29) set the limit of criterion 2 to 0.8, without the margin to the molecular weight, and accepted the
unsettled box; "passed" in the output uses these limits.
The temperatures above are too high like the enthalpies, so rank also fits T = a + b dH to the measured temperatures; its error is that of
leave-one-out. The fit does not change the order.
Checks, not judged: a second start for the two boxes with the fewest molecules, and GeMe4 with only 8 molecules.

    python scripts/benchmark/run_vaporization_liquid.py --mode run         # GPU, 1 process, about 3 h
    python scripts/benchmark/run_vaporization_liquid.py --mode aggregate
    python scripts/benchmark/run_vaporization_liquid.py --mode monomers    # GPU, minutes
    python scripts/benchmark/run_vaporization_liquid.py --mode liquids     # GPU, 1 process, about 6 h
    python scripts/benchmark/run_vaporization_liquid.py --mode continue    # GPU, repeat until no liquid is listed
    python scripts/benchmark/run_vaporization_liquid.py --mode rank
Output: database/mlip/<tag>/derived/vaporization_liquid.json and vaporization_ranking.json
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
LIQUIDS = {"SnMe4": 24, "ZnEt2": 27, "Fe(CO)5": 36, "BiMe3": 32, "SbEt3": 18, "Sb(NMe2)3": 14, "Ge(NMe2)4": 11, "TEOS": 12, "TEMAH": 8, "Hf(OtBu)4": 7}
FLEXIBLE = ("ZnEt2", "SbEt3", "Sb(NMe2)3", "Ge(NMe2)4", "TEOS", "TEMAH", "Hf(OtBu)4")
CHECKS = [("GeMe4", 8, 1), ("Hf(OtBu)4", 7, 2), ("TEMAH", 8, 2)]  # name, molecules, seed
N_CONF, N_GAS_FLEX, GAS_PS, GAS_TAU = 10, 12, 2.0, 100.0  # starting conformers, molecules, ps (twice), fs
HALVES_TOL, SIZE_TOL, ERROR_TOL = 1.0, 2.0, 5.0  # kcal/mol
RANK_TOL = 0.8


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


def simulate(at, n, seed, stages, tau=500.0):
    """Langevin MD through the stages (ps, temperature, pressure in bar or None); samples of the last one: U per molecule (eV) and volume."""
    from ase import units
    from ase.md.langevinbaoab import LangevinBAOAB
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    rng, u, vol = np.random.default_rng(seed), [], []
    MaxwellBoltzmannDistribution(at, temperature_K=stages[0][1], rng=rng)
    for k, (ps, temp, bar) in enumerate(stages):
        npt = {} if bar is None else {"externalstress": -bar * units.bar, "hydrostatic": True, "P_tau": 1000 * units.fs}
        dyn = LangevinBAOAB(at, DT * units.fs, temperature_K=temp, T_tau=tau * units.fs, rng=rng, **npt)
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


def write(rec):
    with open(CKPT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def calculator():
    import torch
    from ase.calculators.mixing import SumCalculator

    torch.cuda.set_per_process_memory_fraction(0.55)
    return SumCalculator([mlip.make_calculator(), rv.d3_calculator()])


def run_continue():
    """PROD_PS more, from the last structure with new velocities, for each liquid whose latest halves differ by more than HALVES_TOL."""
    calc, monos = calculator(), monomers()
    latest = {(r["name"], r["n"], r.get("seed", 1)): r for r in read() if r["phase"] == "liquid"}
    for (name, n, seed), r in latest.items():
        if abs(mean_energy(r)[2]) <= HALVES_TOL:
            continue
        t0, part, m = time.time(), r.get("part", 1) + 1, monos[name]
        at = lattice(m["syms"], np.array(m["pos"]), n, seed)
        at.set_cell(r["cell"])
        at.positions, at.calc = np.array(r["pos"]), calc
        u, vol, rms = simulate(at, n, 100 * part + seed, [(PROD_PS, r["t_k"], P_BAR)])
        write({**r, "part": part, "u_ev": np.round(u, 5).tolist(), "volume": np.round(vol, 1).tolist(), "rms_move": rms,
               "broken": rv.problems(at.get_chemical_symbols(), at.positions, np.array(m["pos"]), n, 1.15)["broken"],
               "pos": np.round(at.positions, 3).tolist(), "cell": at.cell.array.tolist(), "s": round(time.time() - t0)})
        print(name, n, seed, "part", part, "halves", round(mean_energy(read()[-1])[2], 2), flush=True)


def monomers():
    return {r["name"]: r for r in rv._read("clusters") + read() if r["n"] == 1}


def run_monomers():
    """Lowest of N_CONF relaxed conformers."""
    import run_ligand_redistribution as rl

    calc, ref, done = calculator(), rv.reference(), monomers()
    for name in LIQUIDS:
        if name in done:
            continue
        found = []
        for seed in range(1, N_CONF + 1):
            syms, pos = rl._embed(ref[name]["smiles"], seed)
            at = rv._atoms(syms, pos, calc)
            e, fmax = rv._relax(at)
            found.append((e, fmax, list(syms), at.get_positions().tolist()))
        found.sort(key=lambda f: f[0])
        write({"name": name, "phase": "monomer", "n": 1, "syms": found[0][2], "pos": found[0][3], "e_ev": found[0][0], "fmax": found[0][1]})
        print(name, "fmax", found[0][1], "conformers, kcal/mol:", [round((f[0] - found[0][0]) * rv.KCAL, 1) for f in found], flush=True)


def run(jobs):
    """jobs: (name, phase, molecules, seed)."""
    import torch

    calc, ref, monos = calculator(), rv.reference(), monomers()
    done = {(r["name"], r["phase"], r["n"], r.get("seed", 1)) for r in read()}
    for name, phase, n, seed in jobs:
        if (name, phase, n, seed) in done:
            continue
        t0, t, m = time.time(), ref[name]["dh_t_k"], monos[name]
        mono = np.array(m["pos"])
        at = lattice(m["syms"], mono, n, seed, GAS_SPACING if phase == "gas" else None)
        at.pbc = phase == "liquid"
        at.calc = calc
        flex = phase == "gas" and name in FLEXIBLE
        gas_ps = (GAS_PS, GAS_PS) if flex else (EQUIL_PS, PROD_PS)
        stages = [(ps, t, None) for ps in gas_ps] if phase == "gas" else [(HOT_PS, t + T_EXTRA, P_HOT), (EQUIL_PS, t, P_BAR), (PROD_PS, t, P_BAR)]
        u, vol, rms = simulate(at, n, seed, stages, GAS_TAU if flex else 500.0)
        rec = {"name": name, "phase": phase, "n": n, "seed": seed, "t_k": t, "u_ev": np.round(u, 5).tolist(), "volume": np.round(vol, 1).tolist(), "rms_move": rms,
               "broken": rv.problems(at.get_chemical_symbols(), at.positions, mono, n, 1.15)["broken"], "pos": np.round(at.positions, 3).tolist(), "cell": at.cell.array.tolist(), "s": round(time.time() - t0)}
        write(rec)
        print(name, phase, n, seed, "s", rec["s"], "broken", rec["broken"], flush=True)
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


def gas_energy(e_min, n_atoms, t):
    """Mean potential energy of a nonlinear molecule with classical harmonic vibrations, kcal/mol."""
    return e_min * rv.KCAL + (3 * n_atoms - 6) / 2 * rv.R_KCAL * t


def temperatures(dh, dh_measured, t_measured):
    """T = dH / S for each compound, S the mean of measured dH/T of the others."""
    s = np.asarray(dh_measured) / np.asarray(t_measured)
    return np.asarray(dh) * (len(s) - 1) / (s.sum() - s)


def fitted(dh, t_measured):
    """(b, a) of T = a + b dH over all compounds, and T of each compound from the fit to the others."""
    dh, t_measured = np.asarray(dh), np.asarray(t_measured)
    fit = lambda keep: np.polyfit(dh[keep], t_measured[keep], 1)  # noqa: E731
    every = np.arange(len(dh))
    return fit(every), np.array([np.polyval(fit(every != i), dh[i]) for i in every])


def rank():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import MolWt
    from scipy.stats import spearmanr

    ref, recs, monos, rows, checks = rv.reference(), read(), monomers(), [], []
    todo = [(name, SIZES[name][1], 1) for name in SIZES] + [(name, n, 1) for name, n in LIQUIDS.items()] + CHECKS
    for name, n, seed in todo:
        r = [r for r in recs if (r["name"], r["phase"], r["n"], r.get("seed", 1)) == (name, "liquid", n, seed)][-1]  # the latest part
        if not ref[name].get("t_use"):
            continue
        t, m = r["t_k"], monos[name]
        ug, sg, gas = gas_energy(m["e_ev"], len(m["syms"]), t), 0.0, {}
        md = next((g for g in recs if g["name"] == name and g["phase"] == "gas" and g["n"] == N_GAS_FLEX), None)
        if md:
            um, sm, _ = mean_energy(md)
            gas = {"gas_md_minus_formula": round(um - ug, 2), "gas_md_se": round(sm, 2)}
            if abs(um - ug) > max(1.0, 2 * sm):
                ug, sg = um, sm
        ul, sl, hl = mean_energy(r)
        mol = Chem.AddHs(Chem.MolFromSmiles(ref[name]["smiles"]))
        row = {"name": name, "n": n, "seed": seed, "atoms": n * mol.GetNumAtoms(), "box_A": round(float(np.mean(r["volume"])) ** (1 / 3), 1), "t_k": t,
               "dh": round(ug - ul + rv.R_KCAL * t, 2), "se": round(float(np.hypot(sg, sl)), 2), "dh_measured": round(ref[name]["dh_kj"] / 4.184, 2),
               "t_1torr_measured": ref[name]["t_1torr_k"], "mol_weight": round(MolWt(mol), 1), "atoms_per_molecule": mol.GetNumAtoms(), **gas,
               "gas_md_used": sg > 0, "half_shift_liquid": round(hl, 2), "part": r.get("part", 1), "rms_move_A": round(r["rms_move"], 1),
               "broken": rv.problems(m["syms"] * n, np.array(r["pos"]), np.array(m["pos"]), n, 1.15)["broken"],
               "density_g_cm3": round(MolWt(mol) * n / float(np.mean(r["volume"])) * 1.66054, 3), "s": r["s"]}
        (checks if (name, n, seed) in CHECKS else rows).append(row)
    col = {k: np.array([r[k] for r in rows], float) for k in ("dh", "dh_measured", "t_1torr_measured", "mol_weight", "atoms_per_molecule")}
    pred, t_measured = temperatures(col["dh"], col["dh_measured"], col["t_1torr_measured"]), col["t_1torr_measured"]
    for r, x in zip(rows, pred):
        r["t_1torr"] = round(float(x), 1)
    (slope, intercept), loo = fitted(col["dh"], t_measured)
    for r, x in zip(rows, loo):
        r["t_1torr_fit_loo"] = round(float(x), 1)
    error, rho = col["dh"] - col["dh_measured"], {k: round(float(spearmanr(v, t_measured)[0]), 3) for k, v in (
        ("dh_calculated", pred), ("dh_measured", temperatures(col["dh_measured"], col["dh_measured"], t_measured)), ("mol_weight", col["mol_weight"]), ("atoms", col["atoms_per_molecule"]))}
    mae = float(np.abs(error).mean())
    verdict = {"mean_abs_error": round(mae, 2), "mean_error": round(float(error.mean()), 2), "sd_error": round(float(error.std(ddof=1)), 2),
               "rank_correlation": rho, "mean_abs_error_T": round(float(np.abs(pred - t_measured).mean()), 1),
               "fit_T": {"a_k": round(float(intercept), 1), "b_k_per_kcal": round(float(slope), 2), "mean_abs_error_loo": round(float(np.abs(loo - t_measured).mean()), 1)},
               "to_continue": [r["name"] for r in rows if abs(r["half_shift_liquid"]) > HALVES_TOL],
               "passed": mae <= ERROR_TOL and rho["dh_calculated"] >= RANK_TOL and not any(r["broken"] for r in rows)}
    for r in rows + checks:
        print(json.dumps(r))
    print(json.dumps(verdict))
    with open(mlip.derived_path("vaporization_ranking.json"), "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Enthalpy of vaporization (kcal/mol) and 1 Torr temperature (K) of liquids from MD of periodic boxes.",
                                "model": mlip.label() + " + D3", "verdict": verdict, "script": "scripts/benchmark/run_vaporization_liquid.py"},
                   "records": rows, "checks": checks}, fh, indent=1)
        fh.write("\n")


def aggregate():
    from ase.data import atomic_masses, atomic_numbers

    ref, recs, rows = rv.reference(), read(), []
    syms = {r["name"]: r["syms"] for r in rv._read("clusters") if r["n"] == 1}
    for name in SIZES:
        gas = next(r for r in recs if r["name"] == name and r["phase"] == "gas")
        ug, sg, hg = mean_energy(gas)
        for r in (r for r in recs if r["name"] == name and r["phase"] == "liquid" and r["n"] in SIZES[name]):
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
    ap.add_argument("--mode", choices=["run", "aggregate", "monomers", "liquids", "continue", "rank"], required=True)
    trial = [(name, "gas", N_GAS, 1) for name in SIZES] + [(name, "liquid", SIZES[name][i], 1) for i in (0, 1) for name in SIZES]
    liquids = [(name, "gas", N_GAS_FLEX, 1) for name in FLEXIBLE] + [(name, "liquid", n, 1) for name, n in LIQUIDS.items()]
    liquids += [(name, "liquid", n, seed) for name, n, seed in CHECKS]
    {"run": lambda: run(trial), "aggregate": aggregate, "monomers": run_monomers, "liquids": lambda: run(liquids), "continue": run_continue, "rank": rank}[ap.parse_args().mode]()
