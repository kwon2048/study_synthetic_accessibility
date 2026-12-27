"""DFT single points on the MLIP reactants and saddles of the concerted decompositions (docs/physics_filter_ideas.md, item 8)

run_concerted_barriers.py gave barriers 10 kcal/mol above the measured ones. This script asks where the error comes from: the
MLIPs do not follow DFT, or DFT itself is not close to the measurement. No geometry is optimised here: the lowest SevenNet
reactant and the lowest SevenNet saddle of each complex are used as they are, and the models are read on the same two structures.

  PBE         the functional of the SevenNet MatPES-PBE training data (there with plane waves)
  wB97M-V     the functional of the MACE-OMol and ORB-v3-omol training data
  r2SCAN-D4   a third functional that no model was trained on

Settings: closed-shell Kohn-Sham, def2-TZVP (metals of the third row: def2 ECP), density fitting with def2-universal-jkfit, grid level GRID, VV10 once on
the converged density. Checks: the TiNp4 barrier with def2-SVP, and with def2-SVP on the larger grid CHECK_GRID (PBE, r2SCAN-D4).

Criteria fixed before the run:
  a model follows its functional   |E(barrier, model) - E(barrier, its functional)| at most 3 kcal/mol on average
  DFT agrees with the measurement  Delta H = E(DFT barrier) + the SevenNet thermal term, mean |error| at most 5 kcal/mol
                                   (Delta G reported in addition, as in run_concerted_barriers.py)

PBE test (criterion fixed after the three complexes above and before any value of the others): PBE was the only functional to pass,
but it was picked from three after seeing the result. PBE on the other three complexes (CpTaNp2Cl2, Cp*2Hf(CH2Ph)2,
Pt[(CH2)3NMe2]2), as in run_concerted_barriers.py: lowest path by Delta G, the higher step of a path, Delta H (Pt: Delta G).
Passed if the mean |error| of these three is at most 5 kcal/mol. The lowest saddle of every path found by SevenNet is computed.

Limit: saddle and reactant are stationary on the SevenNet surface, not on the DFT one, so the DFT barrier carries a geometry error.

    ~/venvs/pyscf/bin/python scripts/benchmark/run_concerted_barriers_dft.py --mode dft  # WSL, CPU, PySCF
    python scripts/benchmark/run_concerted_barriers_dft.py --mode aggregate              # main env
Output: database/mlip/<tag>/derived/concerted_barriers_dft.json
"""
import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
from run_concerted_barriers import ENERGY_CKPT, MIN_CKPT, REACTIONS, TS_CKPT, _read, lowest, saddle_terms  # noqa: E402

OUT_PATH = mlip.derived_path("concerted_barriers_dft.json")
DFT_CKPT = mlip.data_path("_concerted_barriers_dft_ckpt.jsonl")
PATHS = {"W(CSiMe3)Np3": "carbyne", "Cp*2TiMe2": "alpha", "TiNp4": "alpha"}
NEW = ("CpTaNp2Cl2", "Cp*2Hf(CH2Ph)2", "Pt[(CH2)3NMe2]2")  # PBE test
FUNCTIONALS = {"PBE": ("pbe", None), "r2SCAN-D4": ("r2scan", "d4"), "wB97M-V": ("wb97m_v", None)}
GRID, CHECK_GRID = 3, 5
MAX_MEMORY_MB = 6500
ECP = {"Hf", "Ta", "W", "Pt"}
HA_TO_KCAL = 627.5095


def single_points(syms, pos, basis, functionals, grid=GRID, done=lambda rec: None):
    """[{functional, total energy (Hartree), HOMO-LUMO gap (eV), ...}]; density-fitting integrals and the last density are reused.
    ``done`` is called with each record."""
    from pyscf import dft, gto

    mol = gto.M(atom=list(zip(syms, pos)), basis=basis, ecp={el: basis for el in ECP & set(syms)}, verbose=0, max_memory=MAX_MEMORY_MB)
    out, dm, with_df = [], None, None
    for f in functionals:
        t0 = time.time()
        xc, disp = FUNCTIONALS[f]
        for level, tol in ((min(1, grid), 1e-5), (grid, 1e-7)):  # most cycles on a coarse grid
            mf = dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jkfit")
            mf.with_df = with_df or mf.with_df
            mf.disp, mf.nlc, mf.grids.level, mf.conv_tol = disp, 0, level, tol
            e = mf.kernel(dm0=dm)
            dm, with_df = mf.make_rdm1(), mf.with_df
        if xc.endswith("_v"):  # VV10 once on the converged density
            nlc = dft.Grids(mol)
            nlc.level = 1
            nlc.build()
            e += mf._numint.nr_nlc_vxc(mol, nlc, xc, dm)[1]
        occ = mf.mo_occ > 0
        gap = 27.2114 * (mf.mo_energy[~occ].min() - mf.mo_energy[occ].max())
        out.append({"functional": f, "basis": basis, "grid": grid, "e_ha": float(e), "converged": bool(mf.converged),
                    "gap_ev": round(float(gap), 2), "nao": int(mol.nao), "s": round(time.time() - t0)})
        done(out[-1])
    return out


def structures(name):
    """{None: lowest SevenNet reactant, (path, step): lowest SevenNet saddle}."""
    return {**lowest([r for r in _read(MIN_CKPT) if r["name"] == name], lambda r: None),
            **lowest([r for r in _read(TS_CKPT) if r["name"] == name], lambda r: (r["path"], r["step"]))}


def run_dft():
    every, tz = tuple(FUNCTIONALS), "def2-tzvp"
    jobs = [(n, k, tz, GRID, every) for n, p in PATHS.items() for k in (None, (p, 1))]
    jobs += [("TiNp4", k, "def2-svp", g, f) for g, f in ((GRID, every), (CHECK_GRID, every[:2])) for k in (None, ("alpha", 1))]
    jobs += [(n, k, tz, GRID, ("PBE",)) for n in (*NEW, *PATHS) for k in structures(n)]
    have = {_key(r) for r in _read(DFT_CKPT)}
    for name, k, basis, grid, functionals in jobs:
        todo = [f for f in functionals if (name, k, basis, grid, f) not in have]
        rec = structures(name)[k]
        path, step = k or (None, None)

        def done(o):
            have.add((name, k, basis, grid, o["functional"]))
            with open(DFT_CKPT, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"name": name, "path": path, "step": step, "e_ev": rec["e_ev"], **o}) + "\n")
            print(name, k, o, flush=True)

        if todo:
            single_points(rec["syms"], rec["pos"], basis, todo, grid, done)


def _key(r):
    return r["name"], (r["path"], r["step"]) if r["path"] else None, r["basis"], r["grid"], r["functional"]


def run_aggregate():
    import numpy as np

    from run_ligand_redistribution import OMOL_MODELS
    from run_neutral_ligand_loss import EV_TO_KCAL, thermal_terms

    recs = _read(DFT_CKPT)
    bad = [f"{r['name']} {r['path']} {r['functional']}" for r in recs if not r["converged"]]  # left out
    e = {_key(r): r["e_ha"] * HA_TO_KCAL for r in recs if r["converged"]}
    rnd = lambda d: {k: round(float(v), 1) for k, v in d.items()}  # noqa: E731
    mean = lambda v: round(float(np.mean(np.abs(v))), 1)  # noqa: E731

    def dft(name, k, basis="def2-tzvp", grid=GRID):
        return {f: e[(name, k, basis, grid, f)] - e[(name, None, basis, grid, f)] for f in FUNCTIONALS if (name, k, basis, grid, f) in e}

    def thermal(name, k):
        """Thermal parts (Delta H, Delta G) of a barrier at t_k, SevenNet frequencies."""
        t, s = REACTIONS[name]["t_k"], structures(name)
        r0 = next(r for r in _read(MIN_CKPT) if r["name"] == name and "freqs_cm" in r and r["e_ev"] == s[None]["e_ev"])
        h0, s0 = thermal_terms({"symbols": r0["syms"], "pos": r0["pos"]}, np.array(r0["freqs_cm"]), t)
        h1, s1 = saddle_terms(s[k], t)
        return h1 - h0, h1 - h0 - t * (s1 - s0)

    def measured(name):
        q = REACTIONS[name]
        return {"h": q.get("dh"), "g": round(q["dg"] if "dg" in q else q["dh"] - q["t_k"] * q["ds"] / 1e3, 1)}

    reference = {mlip.label(): "PBE", **{m: "wB97M-V" for m in OMOL_MODELS}}
    energies, out = _read(ENERGY_CKPT), []
    for name, path in PATHS.items():
        k, s = (path, 1), structures(name)
        at = [next(r for r in energies if r["name"] == name and r["path"] == p and r["e_ev"] == s[q]["e_ev"]) for p, q in ((None, None), (path, k))]
        d, (h, g) = dft(name, k), thermal(name, k)
        out.append({"name": name, "path": path, "t_k": REACTIONS[name]["t_k"], "measured_delta_h": measured(name)["h"],
                    "measured_delta_g": measured(name)["g"], "delta_e_dft": rnd(d),
                    "delta_e_model": rnd({m: (at[1][c] - at[0][c]) * EV_TO_KCAL for m in reference for c in ["e_ev" if m == mlip.label() else m]}),
                    "delta_h_dft": rnd({f: v + h for f, v in d.items()}), "delta_g_dft": rnd({f: v + g for f, v in d.items()})})
        print(out[-1])
    summary = {"model_minus_its_functional": {m: mean([r["delta_e_model"][m] - r["delta_e_dft"][f] for r in out]) for m, f in reference.items()},
               **{f"dft_minus_measured_delta_{x}": {f: mean([r[f"delta_{x}_dft"][f] - r[f"measured_delta_{x}"] for r in out]) for f in FUNCTIONALS}
                  for x in "hg"}}
    checks = {f"TiNp4 {b} grid {g}": rnd(dft("TiNp4", ("alpha", 1), b, g)) for b, g in (("def2-tzvp", GRID), ("def2-svp", GRID), ("def2-svp", CHECK_GRID))}

    test, err, err_g = [], {}, {}
    for name in (*NEW, *PATHS):
        paths, s = {}, structures(name)
        for k in s:
            if k is None or "PBE" not in dft(name, k):
                continue
            v, (h, g) = dft(name, k)["PBE"], thermal(name, k)
            row = {"step": k[1], **rnd({"delta_e_pbe": v, "delta_e_sevennet": (s[k]["e_ev"] - s[None]["e_ev"]) * EV_TO_KCAL, "delta_h": v + h, "delta_g": v + g})}
            if k[0] not in paths or row["delta_g"] > paths[k[0]]["delta_g"]:  # the higher step of a path
                paths[k[0]] = row
        best = min(paths, key=lambda p: paths[p]["delta_g"])
        ref = measured(name)
        err_g[name] = paths[best]["delta_g"] - ref["g"]
        err[name] = err_g[name] if ref["h"] is None else paths[best]["delta_h"] - ref["h"]
        test.append({"name": name, "measured_delta_h": ref["h"], "measured_delta_g": ref["g"], "lowest_path": best, "error": round(err[name], 1), "paths": paths})
        print(test[-1])
    pbe = {f"{x}_{label}": mean([d[n] for n in names]) for x, d in (("criterion", err), ("delta_g", err_g))
           for label, names in (("new_3", NEW), ("all_6", (*NEW, *PATHS)))}
    print(json.dumps({"mean_abs": summary, "checks": checks, "pbe_test (limit 5 for criterion_new_3)": pbe, "not converged": bad}, indent=1))
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "DFT single points on the SevenNet reactants and saddles, kcal/mol.", "mean_abs_difference": summary,
                                "checks_delta_e": checks, "pbe_test_mean_abs_error": pbe, "not_converged": bad,
                                "script": "scripts/benchmark/run_concerted_barriers_dft.py"},
                   "records": out, "pbe_test": test}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["dft", "aggregate"], required=True)
    {"dft": run_dft, "aggregate": run_aggregate}[ap.parse_args().mode]()
