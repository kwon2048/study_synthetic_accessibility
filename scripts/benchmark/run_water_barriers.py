"""Barrier of the reaction with water as a stand-in for the surface reaction (docs/physics_filter_ideas.md, item 18): trial with six compounds

The reaction energy failed (run_water_hydrolysis.py): SnEt4, BiPh3 and Bi(CH2SiMe3)3 are favored over the compounds that grow with water.
Does the barrier of the same step explain it? M-L + H2O -> [M(OH)...H...L] -> M-OH + H-L with one water molecule, H from O to the
ligand atom on the metal (C, N or O).

  no growth  SnEt4, BiPh3, Bi(CH2SiMe3)3
  growth     Sn(NMe2)4, Bi(OCMe2iPr)3, InMe3 (control: a metal-carbon bond, as in the three above, that does react on the surface)

  ts          the N_CONF lowest reactant conformers of run_water_hydrolysis.py; water beside every ligand atom X on the metal at N_SITES
              places, O-H 1.25 A and X-H 1.40 A held, the three lowest per conformer start a Sella saddle search (code of
              run_concerted_barriers.py); kept with one imaginary mode above 80 cm-1. SevenNet + D3(BJ), no MD
  neb         the same starts, N_NEB per conformer: water (from the start itself, because a held structure can already be past
              the saddle) and products (H pushed over to X) relaxed, rough NEB between them (N_IMAGES
              images, SevenNet without D3, loose force limit), Sella from its highest image and, for comparison, from the midpoints to both neighbours
              (lower on the band; for Si2Cl6 and CpZr(NMe2)3 the highest image had led to a flat point without an imaginary mode). Added at the request of the user after the
              direct search had failed for 8 of 9 starts of Bi(OCMe2iPr)3 and 7 of 9 of SnEt4; the criteria below were not changed.
              No maximum inside the band: no barrier of its own, the higher end counts
  irc         both ends of the lowest saddle: whole water on one side, H on X and O on the metal on the other; if not, the next saddle.
              A saddle also has to keep every bond of the compound except M-X, without a new one. Added after the search and applied to
              all six: for Bi(CH2SiMe3)3 the held start had broken a Si-CH3 bond and formed Bi-Si, which gave saddles of another molecule
  energies    MACE-OMol and ORB-v3-omol single points (check)
  thermal     harmonic SevenNet + D3 frequencies, ideal gas at 1 bar, modes below 100 cm-1 raised to 100 cm-1

Two molecules become one, so Delta G is judged, not Delta E: Delta G‡ from the separated molecules at the ALD temperature of the working
partner (Sn 175, Bi 150, InMe3 217 degC). The water pressure is the same within a comparison and cancels; the half-life at 1 Torr of
water is printed for orientation.

Criteria fixed before any saddle was calculated (2026-12-29), SevenNet + D3, each by at least MARGIN = 3 kcal/mol (a factor of about 30
in the rate; smaller differences are within the errors between models):
  1  Delta G‡ of the working compound lies below that of the failed one in all three pairs: Sn(NMe2)4 / SnEt4 and
     Bi(OCMe2iPr)3 / BiPh3, Bi(CH2SiMe3)3
  2  Delta G‡ of InMe3 lies below those of SnEt4, BiPh3 and Bi(CH2SiMe3)3 at 217 degC. If it does not, a gas-phase molecule of water does
     not stand for the surface, and item 18 ends here
If both are met, PBE + D3 single points on the same structures must give the same order before more compounds are calculated: the barriers
of the three models were up to 10 kcal/mol above measured ones (item 8).
PASSED, by 13 to 32 kcal/mol, also with MACE-OMol, ORB and PBE-D3. Criterion 2 depends on the check for saddles of another molecule: with the
excluded one of Bi(CH2SiMe3)3 it fails (LOG.md 2026-12-29). Six compounds, chosen because their reaction energy failed: not a filter yet.

    python scripts/benchmark/run_water_barriers.py --mode ts                                 # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode neb                                # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode irc                                # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_water_barriers.py --mode energies    # MACE-OMol, ORB
    ~/venvs/pyscf/bin/python scripts/benchmark/run_water_barriers.py --mode dft              # WSL, CPU, PySCF: PBE-D3(BJ)/def2-TZVP
    python scripts/benchmark/run_water_barriers.py --mode aggregate
Output: database/mlip/<tag>/derived/water_barriers.json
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
import run_concerted_barriers as cb  # noqa: E402
import run_ligand_redistribution as rl  # noqa: E402
import run_water_hydrolysis as wh  # noqa: E402

OUT_PATH = mlip.derived_path("water_barriers.json")
CKPT = {m: mlip.data_path(f"_water_barriers_{m}_ckpt.jsonl") for m in ("ts", "neb", "irc", "min", "energies", "dft")}
PAIRS = [("SnEt4", "Sn(NMe2)4", 175.0), ("BiPh3", "Bi(OCMe2iPr)3", 150.0), ("Bi(CH2SiMe3)3", "Bi(OCMe2iPr)3", 150.0)]  # no, yes, degC
CONTROL, T_CONTROL = "InMe3", 217.0
COMPOUNDS = [*dict.fromkeys(n for a, b, _ in PAIRS for n in (a, b)), CONTROL]
WATER = "H-OH"
N_CONF, N_SITES, MARGIN = 3, 3, 3.0
N_NEB, N_IMAGES, NEB_FMAX, NEB_STEPS = 2, 7, 0.3, 120
BOUND, FREE = 1.25, 1.45  # A: O-H or X-H below BOUND is a bond, above FREE it is not
P_WATER_BAR = 1.33e-3  # 1 Torr
PBE = "PBE-D3"


def _radius(sym):
    from ase.data import atomic_numbers, covalent_radii

    return covalent_radii[atomic_numbers[sym]]


def water_starts(syms, pos, metal, n_sites=N_SITES):
    """[(symbols, positions, O, H, X, held pairs)]: water beside each ligand atom X on the metal (O-M-X 70 degrees), H between O and X."""
    pos, n = np.asarray(pos, dtype=float), len(syms)
    c = syms.index(metal)
    out = []
    for x in range(n):
        v = pos[x] - pos[c]
        if x == c or np.linalg.norm(v) > 1.25 * (_radius(metal) + _radius(syms[x])) or syms[x] == "H":
            continue
        a, r_mo = v / np.linalg.norm(v), _radius(metal) + _radius("O") + 0.1
        b = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        b /= np.linalg.norm(b)
        others = np.delete(pos, [c, x], axis=0)
        places = []
        for phi in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            u = np.cos(np.radians(70)) * a + np.sin(np.radians(70)) * (np.cos(phi) * b + np.sin(phi) * np.cross(a, b))
            o = pos[c] + r_mo * u
            places.append((np.linalg.norm(others - o, axis=1).min(), u, o))
        for _, u, o in sorted(places, key=lambda p: -p[0])[:n_sites]:
            to_x = (pos[x] - o) / np.linalg.norm(pos[x] - o)
            away = u - 0.5 * to_x
            new = np.vstack([pos, o, o + 1.25 * to_x, o + 0.97 * away / np.linalg.norm(away)])
            out.append((syms + ["O", "H", "H"], new, n, n + 1, x, [(n, n + 1, 1.25), (x, n + 1, 1.40), (c, n, r_mo)]))
    return out


def _init_worker():
    wh._init_worker()
    rl._CALC = wh._CALC  # the functions of run_concerted_barriers.py use this one


def _ts_one(name, conf, rec):
    import torch

    torch.cuda.empty_cache()
    found = cb._search(water_starts(rec["syms"], rec["pos"], wh.COMPOUNDS[name][0]))
    return [{"name": name, "conf": conf, "path": "water", "step": 1, **o} for o in found]


def side(x, o, h, acc, c, r_mo):
    """"water" if H is on O only, "product" if it is on X only and O on the metal, else None."""
    oh, xh, mo = (float(np.linalg.norm(x[i] - x[j])) for i, j in ((o, h), (acc, h), (c, o)))
    if oh < BOUND and xh > FREE:
        return "water"
    return "product" if xh < BOUND and oh > FREE and mo < 1.3 * r_mo else None


def _neb_one(name, conf, rec):
    """Rough NEB for the N_NEB lowest held structures of one conformer, then Sella from the highest image and the midpoints beside it."""
    import time

    import torch
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.mep import NEB, idpp_interpolate

    from run_sevenn_decomp_neb_benchmark import _fit_positions, batch_eval, make_batched_neb, optimize_batched_neb

    metal, plain = wh.COMPOUNDS[name][0], rl._CALC.mixer.calcs[0]  # SevenNet without D3: the batched NEB takes one model
    held, out = [], []
    for syms, pos, o, h, x, pairs in water_starts(rec["syms"], rec["pos"], metal):
        e, p = cb.hold(syms, pos, pairs)
        if all(abs(e - q[0]) > 0.01 for q in held):
            held.append((e, p, syms, o, h, x, pos))
    n_bands = 0
    for e, p, syms, o, h, x, pos in sorted(held, key=lambda q: q[0]):
        if n_bands == N_NEB:
            break
        torch.cuda.empty_cache()
        c, base = syms.index(metal), {"name": name, "conf": conf, "path": "water", "step": 1, "e_held_ev": e, "donor": o, "h": h, "acceptor": x}
        r_mo = _radius(metal) + _radius("O")
        water = np.array(pos)
        water[h] = pos[o] + 0.97 * (pos[h] - pos[o]) / np.linalg.norm(pos[h] - pos[o])
        ends = [wh._relax(syms, water), wh._relax(syms, cb.hold(syms, p, [(x, h, 1.08), (o, h, 2.0), (c, o, r_mo)], steps=60)[1])]
        kinds = [None if q is None else side(np.array(q["pos"]), o, h, x, c, r_mo) for q in ends]
        if kinds != ["water", "product"]:
            out.append({**base, "ok": False, "why": f"ends {kinds}"})
            continue
        n_bands += 1
        a, b = (cb._atoms(syms, q["pos"]) for q in ends)
        b.set_positions(_fit_positions(b, a))
        images = [a] + [a.copy() for _ in range(N_IMAGES)] + [b]
        for im, en, f in zip((a, b), *batch_eval(plain, syms, [a.get_positions(), b.get_positions()])):
            im.calc = SinglePointCalculator(im, energy=en, forces=f)
        start = NEB(images, method="improvedtangent")
        start.interpolate()
        idpp_interpolate(start, traj=None, log=None, fmax=0.1, steps=150)
        neb = make_batched_neb(images, plain, 0.1, 1.0)
        info = optimize_batched_neb(neb, NEB_FMAX, NEB_STEPS)
        neb.get_forces()
        band = [cb._atoms(syms, im.get_positions()).get_potential_energy() for im in images]  # with D3
        base.update(band_kcal=[round((v - band[0]) * rl.EV_TO_KCAL, 1) for v in band], neb=info)
        top = int(np.argmax(band))
        if top in (0, len(band) - 1):
            q = ends[0 if top == 0 else 1]
            out.append({**base, "ok": False, "why": "no maximum inside the band", "end": {k: q[k] for k in ("syms", "pos", "e_ev")}})
            continue
        q = [im.get_positions() for im in images]
        for where, start in (("top", q[top]), ("left", 0.5 * (q[top - 1] + q[top])), ("right", 0.5 * (q[top] + q[top + 1]))):
            below, t0 = cb._atoms(syms, start).get_potential_energy() - band[top], time.time()
            ts = cb.saddle(syms, start, o, h, x)
            out.append({**base, "start": where, "start_minus_top_kcal": round(below * rl.EV_TO_KCAL, 1), "s": round(time.time() - t0),
                        "ok": ts is not None, **(ts or {"why": "no saddle"})})
    return out


def _irc_one(rec):
    out = cb._irc_one(rec)[0]
    return [{**out, "conf": rec["conf"]}]


def _freq_one(name, rec):
    return [{"name": name, **{k: rec[k] for k in ("syms", "pos", "e_ev")},
             "freqs_cm": cb._freqs(cb._atoms(rec["syms"], rec["pos"])).round(2).tolist()}]


def _pool(mode, fn, jobs):
    if not jobs:
        return
    with ProcessPoolExecutor(wh.WORKERS, initializer=_init_worker) as pool, open(CKPT[mode], "a", encoding="utf-8") as fh:
        futs = {pool.submit(fn, *j): j[0] for j in jobs}
        for k, fut in enumerate(as_completed(futs), start=1):
            fh.writelines(json.dumps(o) + "\n" for o in fut.result())
            fh.flush()
            print(f"{mode} {k}/{len(futs)}", futs[fut] if isinstance(futs[fut], str) else futs[fut]["name"], flush=True)


def conformers(name):
    """The N_CONF lowest relaxed structures of different energy (0.01 eV)."""
    out = []
    for r in sorted((r for r in wh._read("relax") if r["key"] == name and r["ok"]), key=lambda r: r["e_ev"]):
        if all(abs(r["e_ev"] - o["e_ev"]) > 0.01 for o in out):
            out.append(r)
    return out[:N_CONF]


def run_ts():
    done = {(r["name"], r["conf"]) for r in cb._read(CKPT["ts"])}
    _pool("ts", _ts_one, [(n, k, r) for n in COMPOUNDS for k, r in enumerate(conformers(n)) if (n, k) not in done])


def run_neb():
    done = {(r["name"], r["conf"]) for r in cb._read(CKPT["neb"])}
    _pool("neb", _neb_one, [(n, k, r) for n in COMPOUNDS for k, r in enumerate(conformers(n)) if (n, k) not in done])


def same_compound(rec, mono):
    """The bonds inside the compound are those of its relaxed structure, but for the one from the metal to X."""
    from dimer_search_v2 import _bonds

    n, metal = len(mono["syms"]), mono["syms"].index(wh.COMPOUNDS[rec["name"]][0])
    own = {metal, rec["acceptor"]}
    before, now = ({(i, j) for i, j, _ in _bonds(q["syms"][:n], np.array(q["pos"])[:n]) if {i, j} != own} for q in (mono, rec))
    return before == now


def connects(irc):
    """The two ends are water and products (distances O-H and X-H of each end)."""
    d = sorted(irc["ends_donor_h_acceptor_h"])
    return d[0][0] < BOUND and d[0][1] > FREE and d[1][0] > FREE and d[1][1] < BOUND


def saddles():
    """{name: lowest saddle of both searches}, without those of another molecule or whose IRC does not join water and products."""
    mono = wh.lowest("relax")
    wrong = {(r["name"], r["e_ev"]) for r in cb._read(CKPT["irc"]) if not connects(r)}
    recs = [r for r in cb._read(CKPT["ts"]) + cb._read(CKPT["neb"]) if r["ok"] and (r["name"], r["e_ev"]) not in wrong
            and same_compound(r, mono[r["name"]])]
    return cb.lowest(recs, lambda r: r["name"])


def run_irc():
    while True:
        done = {(r["name"], r["e_ev"]) for r in cb._read(CKPT["irc"])}
        todo = [(r,) for n, r in saddles().items() if (n, r["e_ev"]) not in done]
        if not todo:
            break
        _pool("irc", _irc_one, todo)
    done, low = {r["name"] for r in cb._read(CKPT["min"])}, wh.lowest("relax")
    _pool("min", _freq_one, [(n, low[n]) for n in (*COMPOUNDS, WATER) if n not in done])


def run_energies():
    from ase import Atoms

    recs = [("min", r) for r in cb._read(CKPT["min"])] + [("ts", r) for r in saddles().values()]
    out = [{"kind": k, "name": r["name"], "e_ev": r["e_ev"]} for k, r in recs]
    for model in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(model)
        for (_, r), o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1)
            o[model] = float(calc.get_potential_energy(at))
    with open(CKPT["energies"], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def run_dft():
    """PBE-D3(BJ)/def2-TZVP on the reactants, water and the lowest saddles; smallest structures first."""
    import run_concerted_barriers_dft as cd

    cd.ECP |= {"In", "Sn", "Bi"}
    cd.FUNCTIONALS[PBE] = ("pbe", "d3bj")
    done = {(r["kind"], r["name"], r["e_ev"]) for r in cb._read(CKPT["dft"])}
    recs = [("min", r) for r in cb._read(CKPT["min"])] + [("ts", r) for r in saddles().values()]
    for kind, r in sorted(recs, key=lambda q: len(q[1]["syms"])):
        if (kind, r["name"], r["e_ev"]) in done:
            continue
        o = cd.single_points(r["syms"], r["pos"], "def2-tzvp", [PBE])[0]
        with open(CKPT["dft"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": kind, "name": r["name"], "e_ev": r["e_ev"], PBE: o["e_ha"] * cd.HA_TO_KCAL / rl.EV_TO_KCAL, **o}) + "\n")
        print(kind, r["name"], len(r["syms"]), o, flush=True)


def half_life_s(dg_kcal, temp_k, p_bar=P_WATER_BAR):
    """Half-life (s) of the compound in water vapor of p_bar, from Delta G‡ at 1 bar (transition state theory)."""
    return float(np.log(2) / (2.083662e10 * temp_k * p_bar * np.exp(-dg_kcal / (1.987204e-3 * temp_k))))  # kB/h in 1/(s K), R in kcal/mol/K


def verdict(dg):
    """{criterion: met} from Delta G‡ by (name, degC)."""
    return {"1": all(dg[b, t] <= dg[a, t] - MARGIN for a, b, t in PAIRS),
            "2": all(dg[CONTROL, T_CONTROL] <= dg[a, T_CONTROL] - MARGIN for a, _, _ in PAIRS)}


def run_aggregate():
    from run_neutral_ligand_loss import thermal_terms

    mins, ts = {r["name"]: r for r in cb._read(CKPT["min"])}, cb._read(CKPT["ts"]) + cb._read(CKPT["neb"])
    energies, irc = cb._read(CKPT["energies"]), {(r["name"], r["e_ev"]): r for r in cb._read(CKPT["irc"])}
    models = [wh.JUDGED] + (list(rl.OMOL_MODELS) if energies else [])
    dft = [r for r in cb._read(CKPT["dft"]) if r["converged"]]
    current = {("min", n, r["e_ev"]) for n, r in mins.items()} | {("ts", n, r["e_ev"]) for n, r in saddles().items()}
    if current <= {(r["kind"], r["name"], r["e_ev"]) for r in dft}:
        models.append(PBE)

    def energy(model, kind, name):
        """Lowest energy of the model (eV)."""
        if model == wh.JUDGED:
            return mins[name]["e_ev"] if kind == "min" else saddles()[name]["e_ev"]
        if model == PBE:
            return next(r[PBE] for r in dft if (r["kind"], r["name"], r["e_ev"]) in current and (r["kind"], r["name"]) == (kind, name))
        return min(e[model] for e in energies if (e["kind"], e["name"]) == (kind, name))

    dg, out = {m: {} for m in models}, []
    for name in COMPOUNDS:
        found = [r for r in ts if r["name"] == name]
        rec = {"name": name, "grows": name in {b for _, b, _ in PAIRS} | {CONTROL}, "saddles": sum(r["ok"] for r in found), "searches": len(found)}
        out.append(rec)
        if name not in saddles():
            continue
        s, metal = saddles()[name], wh.COMPOUNDS[name][0]
        x, n = np.array(s["pos"]), len(mins[name]["syms"])
        i = irc.get((name, s["e_ev"]), {})
        rec.update(imag_cm1=min(s["freqs_cm"]), acceptor=s["syms"][s["acceptor"]], d_o_h=s["d_donor_h"], d_x_h=s["d_acceptor_h"],
                   d_m_o=round(float(np.linalg.norm(x[n] - x[s["syms"].index(metal)])), 3), irc_ends_o_h_x_h=i.get("ends_donor_h_acceptor_h"),
                   delta_e={m: round((energy(m, "ts", name) - energy(m, "min", name) - energy(m, "min", WATER)) * rl.EV_TO_KCAL, 1) for m in models})
        for t_c in sorted({t for a, b, t in PAIRS if name in (a, b)} | {T_CONTROL}):
            t = t_c + 273.15
            h, entropy = cb.saddle_terms(s, t)
            for m in (name, WATER):
                h0, s0 = thermal_terms({"symbols": mins[m]["syms"], "pos": mins[m]["pos"]}, np.array(mins[m]["freqs_cm"]), t)
                h, entropy = h - h0, entropy - s0
            for m in models:
                dg[m][name, t_c] = float((energy(m, "ts", name) - energy(m, "min", name) - energy(m, "min", WATER)) * rl.EV_TO_KCAL + h - t * entropy)
            rec[f"delta_g_{t_c:.0f}C"] = {m: round(dg[m][name, t_c], 1) for m in models}
            rec[f"half_life_s_{t_c:.0f}C"] = float(f"{half_life_s(dg[wh.JUDGED][name, t_c], t):.1e}")
    for r in out:
        print(r)
    met = {}
    if all("delta_e" in r for r in out):
        met = {m: verdict(dg[m]) for m in models}
        for m in models:
            print(m, met[m], {f"{b} - {a}": round(dg[m][b, t] - dg[m][a, t], 1) for a, b, t in PAIRS},
                  {f"{CONTROL} - {a}": round(dg[m][CONTROL, T_CONTROL] - dg[m][a, T_CONTROL], 1) for a, _, _ in PAIRS})
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Barrier (kcal/mol, 1 bar) of M-L + H2O -> M-OH + H-L from the separated molecules. Criteria: docstring "
                                               "of the script; judged: " + wh.JUDGED, "script": "scripts/benchmark/run_water_barriers.py"},
                   "criteria_met": met, "records": out}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["ts", "neb", "irc", "energies", "dft", "aggregate"], required=True)
    {"ts": run_ts, "neb": run_neb, "irc": run_irc, "energies": run_energies, "dft": run_dft, "aggregate": run_aggregate}[ap.parse_args().mode]()
