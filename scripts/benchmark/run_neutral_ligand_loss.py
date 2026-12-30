"""Temperature at which a complex loses a neutral ligand (CO, PF3, diene, amine, THF, phen, ...).

A neutral ligand leaves without a radical pair, so its loss is an equilibrium set by Delta G(T), not a homolytic bond
strength: M-L -> M + L, Delta G(T) = Delta E + Delta H_corr(T) - T Delta S(T). ``t_loss_c`` is the temperature at which
half of the complex is dissociated at a total pressure of 1 Torr. Compare it with the source temperature.

  Delta E         each ensemble model on the relaxed BDE-cut geometries of the active MLIP (already stored)
  corrections     harmonic frequencies of the active MLIP (finite differences of its forces), ideal gas; modes below
                  100 cm-1 are set to 100 cm-1. No symmetry numbers: CO and PF3 complexes would lose the ligand
                  somewhat earlier. With 50 cm-1 instead, t_loss_c rises by 15 to 40 C for the Ce and Tm adducts.

Records: every neutral ligand in the 295 ensemble molecules and the 78 matched-series compounds. A cut is found
by the formula of the ligand; equal ligands are counted once.

    python scripts/benchmark/run_neutral_ligand_loss.py --mode hessian                        # main env, GPU; also lists the geometries
    .venv_mace_orb/Scripts/python scripts/benchmark/run_neutral_ligand_loss.py --mode energies  # MACE-OMol, ORB
    python scripts/benchmark/run_neutral_ligand_loss.py --mode aggregate
Output: database/mlip/<tag>/derived/neutral_ligand_loss.json
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402

OUT_PATH = mlip.derived_path("neutral_ligand_loss.json")
FREQ_CKPT = mlip.data_path("_neutral_ligand_loss_freq_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_neutral_ligand_loss_energy_ckpt.jsonl")
GEOMS_CKPT = mlip.data_path("_neutral_ligand_loss_geoms_ckpt.jsonl")  # .venv_mace_orb has no RDKit
SERIES_PATH = os.path.join(mlip.PROJECT_ROOT, "database", "external", "literature_matched_series_eval.json")
SERIES_CKPT = mlip.data_path("_literature_matched_series_ckpt.jsonl")
OMOL = ("MACE-OMol", "ORB-v3-omol")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
EV_TO_KCAL = 23.060548
SQRT_EV_A2_AMU_TO_CM = 521.4709  # sqrt(eV/A^2/amu) in cm-1
MIN_FREQ_CM = 100.0  # softer (and imaginary) modes are raised to this value
PRESSURE_PA = 133.322  # 1 Torr
T_REF_K = 423.15
# Source temperature (C) used in the paper of a matched series
SOURCE_TEMP_C = {"S04_Ce_thd3_adducts": 170.0,  # Zhao 2024, 10.3390/molecules29132987: 170 C, 0.3 Torr
                 "S05_Tm_fluoroacac": 100.0}  # Fuhrmann 2023, fuhrmann2023TmFluoroacac: sublimation at 100 C in vacuo

_CALC = None


def neutral_ligands(smiles):
    """{SMILES: element Counter} of the ligands (with H) that leave as closed-shell neutral molecules: bond order to
    the metals minus ligand charge is zero, whether drawn dative (``<-O1CCCC1``) or charge-separated ([In-]-[O+])."""
    from rdkit import Chem

    from element_physics import _METALLOID_Z, is_coordination_center_atom

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    centers = {a.GetIdx() for a in mol.GetAtoms() if is_coordination_center_atom(a.GetSymbol(), a.GetAtomicNum())
               and a.GetAtomicNum() not in _METALLOID_Z}
    free = Chem.RWMol(mol)
    orders = {}  # ligand atom -> covalent bond orders to the metals
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (i in centers) != (j in centers):
            free.RemoveBond(i, j)
            dative = b.GetBondType() == Chem.BondType.DATIVE
            orders.setdefault(i if j in centers else j, []).append(0.0 if dative else b.GetBondTypeAsDouble())
    out = {}
    for frag in Chem.GetMolFrags(free):
        bound = [o for i in frag for o in orders.get(i, [])]
        if bound and not centers & set(frag) and sum(bound) == sum(mol.GetAtomWithIdx(i).GetFormalCharge() for i in frag):
            lig = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(free, frag), sanitize=False)
            out[Chem.MolToSmiles(Chem.RemoveHs(lig, sanitize=False))] = Counter(
                mol.GetAtomWithIdx(i).GetSymbol() for i in frag)
    return out


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def reactions():
    """[{id, name, ligand, geoms: [complex, rest, ligand], ...}] with the stored relaxed geometries."""
    from element_physics import close_kappa1_chelates

    relaxed = _read(mlip.derived_path("ensemble_relaxed_198.json"))["records"]
    items = [({"id": g["id"], "name": g["name"]}, close_kappa1_chelates(g["smiles"]),
              relaxed[g["id"]].get("relaxed_geoms")) for g in _read(mlip.derived_path("ensemble_geoms_198.json"))["records"]]
    with open(SERIES_CKPT, encoding="utf-8") as fh:
        ckpt = {(o["name"], o["relax_smiles"]): o["relaxed_geoms"] for o in map(json.loads, filter(str.strip, fh))}
    for r in _read(SERIES_PATH)["records"]:
        items.append(({"id": "series:" + r["name"], "name": r["name"], "series": r["series"],
                       "outcome": r["outcome_verified"], "hold_reasons": r["hold_reasons"]},
                      r["relax_smiles"], ckpt[(r["name"], r["relax_smiles"])]))
    out = []
    for info, smiles, geoms in items:
        if not geoms or not geoms.get("mono"):
            continue
        for ligand, formula in neutral_ligands(smiles).items():
            for cut in geoms["cuts"]:
                frags = cut.get("frags") or []
                hit = [k for k, f in enumerate(frags) if Counter(f["symbols"]) == formula]
                if hit:
                    out.append({**info, "ligand": ligand, "geoms": [geoms["mono"], frags[1 - hit[0]], frags[hit[0]]]})
                    break
            else:
                print(f"  [warn] {info['id']}: no stored cut removes {ligand}")
    return out


def species(rxns):
    return {mlip.geometry_hash(g): g for r in rxns for g in r["geoms"]}


def hessian(atoms, step=0.01):
    """Central finite differences of the forces, eV/A^2 (``step`` in A)."""
    pos0 = atoms.get_positions()
    n = pos0.size
    hess = np.zeros((n, n))
    for i in range(n):
        f = []
        for sign in (1, -1):
            pos = pos0.copy()
            pos[i // 3, i % 3] += sign * step
            atoms.set_positions(pos)
            f.append(atoms.get_forces().ravel())
        hess[i] = (f[1] - f[0]) / (2 * step)
    atoms.set_positions(pos0)
    return (hess + hess.T) / 2


def frequencies(hess, symbols, pos):
    """Harmonic frequencies (cm-1, imaginary ones negative) without translation and rotation."""
    m = np.array([atomic_masses[atomic_numbers[s]] for s in symbols])
    pos = np.asarray(pos, dtype=float)
    r = pos - (pos * m[:, None]).sum(0) / m.sum()
    sq = np.sqrt(m)[:, None]
    rigid = [(np.broadcast_to(e, r.shape) * sq).ravel() for e in np.eye(3)] + [(np.cross(e, r) * sq).ravel() for e in np.eye(3)]
    u, s, _ = np.linalg.svd(np.array(rigid).T, full_matrices=False)
    u = u[:, s > 1e-3 * s[0]]  # 5 for a linear molecule
    p = np.eye(len(u)) - u @ u.T
    w = np.linalg.eigvalsh(p @ (hess / np.sqrt(np.outer(np.repeat(m, 3), np.repeat(m, 3)))) @ p)
    w = np.sort(w[np.argsort(np.abs(w))[u.shape[1]:]])
    return np.sign(w) * np.sqrt(np.abs(w)) * SQRT_EV_A2_AMU_TO_CM


def thermal_terms(geom, freqs, temp_k):
    """(H(T) - E, S(T)) of an ideal gas at 1 bar, kcal/mol and kcal/mol/K."""
    from ase.thermochemistry import IdealGasThermo

    atoms = Atoms(geom["symbols"], positions=geom["pos"])
    inertia = atoms.get_moments_of_inertia()
    shape = "linear" if inertia[0] < 1e-3 * inertia[2] else "nonlinear"
    gas = IdealGasThermo(np.maximum(np.abs(freqs), MIN_FREQ_CM) * units.invcm, shape, atoms=atoms, symmetrynumber=1, spin=0)
    return (gas.get_enthalpy(temp_k, verbose=False) * EV_TO_KCAL,
            gas.get_entropy(temp_k, 1.0e5, verbose=False) * EV_TO_KCAL)


def quasi_rrho_terms(geom, freqs, temp_k, saddle=False):
    """thermal_terms with the quasi-RRHO entropy of Grimme (10.1002/chem.201200497): below MIN_FREQ_CM a mode goes over from a harmonic
    oscillator to a free rotor instead of being raised. Enthalpy harmonic, small imaginary modes as real ones; the lowest mode of a saddle
    is left out."""
    from ase.thermochemistry import HarmonicMode, RRHOMode

    h, s = thermal_terms(geom, freqs, temp_k)
    freqs, inertia = np.sort(freqs), float(np.mean(Atoms(geom["symbols"], positions=geom["pos"]).get_moments_of_inertia()))
    raised = [HarmonicMode(max(abs(f), MIN_FREQ_CM) * units.invcm) for f in freqs]
    modes = [RRHOMode(max(abs(f), 1.0) * units.invcm, inertia, tau=MIN_FREQ_CM) for f in freqs[int(saddle):]]
    for sign, group in ((-1, raised), (1, modes)):
        h += sign * EV_TO_KCAL * sum(m.get_internal_energy(temp_k, contributions=False) for m in group)
        s += sign * EV_TO_KCAL * sum(m.get_entropy(temp_k, contributions=False) for m in group)
    return h, s


def reaction_terms(geoms, freqs, temp_k):
    """(Delta H_corr, Delta S) of complex -> rest + ligand."""
    c, rest, lig = (thermal_terms(g, f, temp_k) for g, f in zip(geoms, freqs))
    return rest[0] + lig[0] - c[0], rest[1] + lig[1] - c[1]


def loss_temperature_c(de_kcal, terms, pressure_pa=PRESSURE_PA):
    """Temperature (C) where half of the complex is dissociated: K = alpha^2/(1 - alpha^2) p = p/3 at alpha = 1/2.
    ``terms(T)`` gives (Delta H_corr, Delta S). -273 if it is dissociated at any temperature, ``None`` above 2000 K."""
    from scipy.optimize import brentq

    r_kcal = units.kB * EV_TO_KCAL

    def excess(t):
        dh, ds = terms(t)
        return de_kcal + dh - t * ds + r_kcal * t * np.log(pressure_pa / 1.0e5 / 3.0)

    if excess(50.0) <= 0:
        return -273.0
    if excess(2000.0) > 0:
        return None
    return round(brentq(excess, 50.0, 2000.0, xtol=0.1) - 273.15, 0)


def _init_worker():
    global _CALC
    import torch

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.6 / WORKERS)
    _CALC = mlip.make_calculator()


def _freq_one(key, geom):
    atoms = Atoms(geom["symbols"], positions=geom["pos"], cell=[45.0] * 3, pbc=False)
    atoms.center()
    atoms.calc = _CALC
    return key, frequencies(hessian(atoms), geom["symbols"], geom["pos"]).round(2).tolist()


def _load_ckpt(path, field):
    """{geometry hash: value} of a checkpoint file."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return {o["key"]: o[field] for o in map(json.loads, filter(str.strip, fh))}


def run_hessian():
    done = _load_ckpt(FREQ_CKPT, "freqs_cm")
    geoms = species(reactions())
    with open(GEOMS_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"key": k, "geom": g}) + "\n" for k, g in geoms.items())
    todo = {k: g for k, g in geoms.items() if k not in done}
    print(f"{mlip.label()}: {len(todo)} of {len(todo) + len(done)} Hessians to compute", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool, open(FREQ_CKPT, "a", encoding="utf-8") as ck:
        for fut in as_completed([pool.submit(_freq_one, k, g) for k, g in todo.items()]):
            key, freqs = fut.result()
            ck.write(json.dumps({"key": key, "freqs_cm": freqs}) + "\n")
            ck.flush()


def run_energies():
    from run_umlip_ensemble_198 import _single_point

    done = _load_ckpt(ENERGY_CKPT, "e_ev")
    todo = {k: g for k, g in _load_ckpt(GEOMS_CKPT, "geom").items() if k not in done}
    print(f"{len(todo)} geometries to evaluate", flush=True)
    values = {k: {} for k in todo}
    for name in OMOL:
        calc = mlip.OmolSinglePoint(name)
        for k, g in todo.items():
            values[k][name] = _single_point(calc, g["symbols"], g["pos"], True)
    with open(ENERGY_CKPT, "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"key": k, "e_ev": v}) + "\n" for k, v in values.items())


def run_aggregate():
    freqs, energies = _load_ckpt(FREQ_CKPT, "freqs_cm"), _load_ckpt(ENERGY_CKPT, "e_ev")
    out = []
    for r in reactions():
        geoms = r.pop("geoms")
        keys = [mlip.geometry_hash(g) for g in geoms]
        f = [freqs[k] for k in keys]
        e = {mlip.label(): [g["e_ev"] for g in geoms], **{m: [energies[k][m] for k in keys] for m in OMOL}}
        de = {m: (v[1] + v[2] - v[0]) * EV_TO_KCAL for m, v in e.items()}
        dh, ds = reaction_terms(geoms, f, T_REF_K)
        t_loss = {m: loss_temperature_c(v, lambda t: reaction_terms(geoms, f, t)) for m, v in de.items()}
        rec = {**r, "geom_hash": keys[0], "delta_e_kcal_mol": {m: round(v, 2) for m, v in de.items()},
               "delta_h_corr_kcal_mol": round(dh, 2), "delta_s_cal_mol_k": round(ds * 1000, 1), "t_loss_c": t_loss,
               "t_loss_median_c": loss_temperature_c(float(np.median(list(de.values()))), lambda t: reaction_terms(geoms, f, t))}
        if r.get("series") in SOURCE_TEMP_C:
            rec["source_temp_c"] = SOURCE_TEMP_C[r["series"]]
        out.append(rec)
    out.sort(key=lambda x: (x["t_loss_median_c"] is None, x["t_loss_median_c"]))
    meta = {"description": "Loss of a neutral ligand: Delta E per model, thermal terms at 423.15 K (1 bar), and the "
                           "temperature where half of the complex is dissociated at 1 Torr (null above 2000 K).",
            "script": "scripts/benchmark/run_neutral_ligand_loss.py", "frequencies": mlip.label(),
            "min_freq_cm": MIN_FREQ_CM, "pressure_pa": PRESSURE_PA, "n": len(out)}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "records": out}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    for x in out:
        print(f"{str(x['t_loss_median_c']):>7s} C  {x.get('outcome', '-'):5s} source={x.get('source_temp_c', '-')!s:6s} "
              f"dE={list(x['delta_e_kcal_mol'].values())} {x['name']} - {x['ligand']}")
    print("wrote", len(out), "records to", os.path.relpath(OUT_PATH, mlip.PROJECT_ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["hessian", "energies", "aggregate"], required=True)
    {"hessian": run_hessian, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
