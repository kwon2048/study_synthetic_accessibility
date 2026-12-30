"""Barriers of concerted decompositions (H transfer inside the complex) against measured ones (docs/physics_filter_ideas.md, item 8)

Stage A: six closed-shell complexes whose activation parameters were measured in solution. The first five are quoted with
their sources by Cheon 1997 (10.1021/ja970811b), the Pt complex is Lastowski 2024 (10.1021/acs.organomet.4c00186).
Cheon gives one pair of values for CpTaNp2X2, X = Cl or Br; they are taken for Cl.

  reactants    N_SEEDS embeddings, SevenNet relaxation (fmax 0.02)
  ts           for each path the transferring H of the N_CONF lowest conformers (alpha, carbyne: of all) is held between donor
               and acceptor, the N_TS lowest results start a Sella saddle search; kept if there is one imaginary mode above
               80 cm-1.
               alpha: H of an M-CH2/CH3 carbon to another M-C carbon; gamma: H of a neopentyl CH3 to another M-C carbon;
               ortho: H of a benzyl ring; ring: H of a Cp* CH3; carbyne: alpha H to the carbyne carbon;
               beta: beta-H to the metal with that ligand's N off, then reductive elimination (H to the other alkyl). The H
               transfer itself has no saddle (downhill once C-H points at the metal), so both steps are resolved by NEB, Sella
               and IRC (PathResolver of run_sevenn_decomp_neb_benchmark.py)
  irc          both ends of the lowest saddle of each path (Sella IRC)
  energies     MACE-OMol and ORB single points on every reactant and saddle; each model takes its own lowest ones
  thermal      harmonic SevenNet frequencies, ideal gas, modes below 100 cm-1 raised to 100 cm-1

Criterion fixed before the run (median of the three models, lowest path; for beta the higher of its two saddles): mean absolute
error of the six measured values at most 5 kcal/mol (Delta H for five, Delta G for Pt). Reported in addition: the error of
Delta G at T_K for all six, because Delta H and Delta S of one Eyring plot compensate each other (CpTaNp2X2: 10.7 and -36 in
chloroform, 21 and -4 in benzene, but the same Delta G).

    python scripts/benchmark/run_concerted_barriers.py --mode reactants                       # main env, GPU, 2 workers
    python scripts/benchmark/run_concerted_barriers.py --mode ts                              # main env, GPU, 2 workers
    python scripts/benchmark/run_concerted_barriers.py --mode irc                             # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_concerted_barriers.py --mode energies # MACE-OMol, ORB
    python scripts/benchmark/run_concerted_barriers.py --mode aggregate
Output: database/mlip/<tag>/derived/concerted_barriers.json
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

OUT_PATH = mlip.derived_path("concerted_barriers.json")
MIN_CKPT = mlip.data_path("_concerted_barriers_min_ckpt.jsonl")
TS_CKPT = mlip.data_path("_concerted_barriers_ts_ckpt.jsonl")
IRC_CKPT = mlip.data_path("_concerted_barriers_irc_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_concerted_barriers_energy_ckpt.jsonl")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
N_SEEDS, N_CONF, N_TS = 8, 2, 3
ALL_CONF = ("alpha", "carbyne")
IMAG_MIN_CM = 80.0
CP, CPS = "[cH-]1cccc1", "C[c-]1c(C)c(C)c(C)c1C"
NP = "CC(C)(C)C"  # sigma ligands: the first atom binds the metal
REACTIONS = {  # paths; measured Delta H (kcal/mol), Delta S (cal/mol/K) or Delta G; temperature of Delta G
    "TiNp4": {"smiles": "CC(C)(C)C[Ti](CC(C)(C)C)(CC(C)(C)C)CC(C)(C)C", "paths": ("alpha", "gamma"),
              "dh": 21.5, "ds": -16.6, "t_k": 353.15},
    "CpTaNp2Cl2": {"pi": ("Ta", [CP], [NP, NP, "Cl", "Cl"]), "paths": ("alpha", "gamma"), "dh": 21.0, "ds": -4.0, "t_k": 373.15},
    "W(CSiMe3)Np3": {"smiles": "C[Si](C)(C)C#[W](CC(C)(C)C)(CC(C)(C)C)CC(C)(C)C", "paths": ("carbyne",),
                     "dh": 27.5, "ds": -2.0, "t_k": 373.15},
    "Cp*2TiMe2": {"pi": ("Ti", [CPS, CPS], ["C", "C"]), "paths": ("alpha", "ring"), "dh": 27.6, "ds": -2.9, "t_k": 373.15},
    "Cp*2Hf(CH2Ph)2": {"pi": ("Hf", [CPS, CPS], ["Cc1ccccc1", "Cc1ccccc1"]), "paths": ("alpha", "ring", "ortho"),
                       "dh": 34.0, "ds": 1.0, "t_k": 373.15},
    "Pt[(CH2)3NMe2]2": {"smiles": "C[N]1(C)CCC[Pt]2<-1CCC[N]->2(C)C", "paths": ("beta",), "dg": 29.9, "t_k": 383.15},
}


def molecule(name):
    """RDKit molecule with H of a reactant; pi ligands are bound by dative bonds from every ring atom."""
    from rdkit import Chem

    r = REACTIONS[name]
    if "smiles" in r:
        return Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
    metal, rings, sigma = r["pi"]
    m = Chem.RWMol()
    center = Chem.Atom(metal)
    center.SetFormalCharge(len(rings))
    center.SetNoImplicit(True)
    m.AddAtom(center)
    for smi in rings + sigma:
        lig, off = Chem.MolFromSmiles(smi), m.GetNumAtoms()
        m.InsertMol(lig)
        if smi in rings:
            for a in lig.GetAtoms():
                if a.GetIsAromatic():
                    m.AddBond(off + a.GetIdx(), 0, Chem.BondType.DATIVE)
        else:
            m.AddBond(0, off, Chem.BondType.SINGLE)
    Chem.SanitizeMol(m)
    return Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(m)))


def _metal(mol):
    from element_physics import find_central_atom_intrinsic

    return find_central_atom_intrinsic(mol)[0]


def transfers(mol, path):
    """[(donor C, its H atoms, acceptor atom, N to detach or None)] of a path."""
    from rdkit import Chem

    m = _metal(mol)
    bonds = {b.GetOtherAtomIdx(m): b.GetBondType() for b in mol.GetAtomWithIdx(m).GetBonds()}
    carbon = lambda kind: [i for i, t in bonds.items() if t == kind and mol.GetAtomWithIdx(i).GetSymbol() == "C"]  # noqa: E731
    alkyl = carbon(Chem.BondType.SINGLE)
    heavy = lambda i, skip: [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()  # noqa: E731
                             if a.GetSymbol() == "C" and a.GetIdx() not in (m, skip)]
    hs = lambda i: [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.GetSymbol() == "H"]  # noqa: E731
    out = []
    if path == "beta":
        nitrogen = [i for i, t in bonds.items() if mol.GetAtomWithIdx(i).GetSymbol() == "N"]
        free = Chem.RWMol(mol)
        for i in bonds:
            free.RemoveBond(m, i)
        ligands = Chem.GetMolFrags(free)
        for a in alkyl:
            own = next(f for f in ligands if a in f)
            out += [(b, hs(b), m, next(n for n in nitrogen if n in own)) for b in heavy(a, None)]
        return out
    donors = {}  # donor -> alkyl carbon of the same ligand
    if path in ("alpha", "carbyne"):
        donors = {a: a for a in alkyl}
    elif path in ("gamma", "ortho"):
        donors = {g: a for a in alkyl for b in heavy(a, None) for g in heavy(b, a) if hs(g)}
    elif path == "ring":
        donors = {c: None for r in carbon(Chem.BondType.DATIVE) for c in heavy(r, None) if len(hs(c)) == 3}
    acceptors = carbon(Chem.BondType.TRIPLE) if path == "carbyne" else alkyl
    return [(d, hs(d), a, None) for d, own in donors.items() for a in acceptors if a != own]


def embed(name, seed):
    from hapticity import embed_hapto_3d

    if "smiles" in REACTIONS[name]:
        return rl._embed(REACTIONS[name]["smiles"], seed)
    mol = molecule(name)
    return [a.GetSymbol() for a in mol.GetAtoms()], embed_hapto_3d(mol, _metal(mol), seed)


def _atoms(syms, pos):
    from ase import Atoms

    at = Atoms(syms, positions=pos, cell=[60.0] * 3, pbc=False)
    at.center()
    at.calc = rl._CALC
    return at


def _freqs(at):
    from run_neutral_ligand_loss import frequencies, hessian

    return frequencies(hessian(at), at.get_chemical_symbols(), at.get_positions())


def _reactant_one(name, seed):
    from dimer_search_v2 import relax

    syms, pos = embed(name, seed)
    res = relax(syms, pos, rl._CALC, steps=800, fmax=0.02)
    if res is None:
        return [{"name": name, "seed": seed, "ok": False}]
    return [{"name": name, "seed": seed, "ok": True, "syms": syms, "pos": np.round(res[1], 4).tolist(), "e_ev": res[0],
             "fmax": round(res[3], 4)}]


def hold(syms, pos, pairs, steps=150):
    """(energy, positions) after a relaxation with the pairs (i, j, distance) held; X of the first pair is put in place first."""
    from ase.optimize import FIRE

    from run_sevenn_decomp_neb_benchmark import BondRestraint

    at = _atoms(syms, pos)
    at.set_constraint(BondRestraint(pairs))
    FIRE(at, maxstep=0.1, logfile=None).run(fmax=0.1, steps=steps)
    at.set_constraint()
    return float(at.get_potential_energy()), at.get_positions()


def saddle(syms, pos, donor, h, acceptor, mode=None):
    """Sella saddle search along the H transfer, or along mode (n x 3) if given; None unless converged with one imaginary mode above IMAG_MIN_CM."""
    from sella import Sella

    at = _atoms(syms, pos)
    if mode is None:
        tangent = np.zeros((len(syms), 3))
        v = at.positions[acceptor] - at.positions[donor]
        tangent[h] = v / np.linalg.norm(v)
    else:
        tangent = mode / np.linalg.norm(mode)
    opt = Sella(at, order=1, internal=False, logfile=None)
    opt.pes.v0 = tangent.ravel() @ opt.pes.get_Ufree()
    if not opt.run(fmax=0.02, steps=400):
        return None
    freqs = _freqs(at)
    if (freqs < -IMAG_MIN_CM).sum() != 1:
        return None
    x = at.get_positions()
    return {"syms": syms, "pos": np.round(x, 4).tolist(), "e_ev": float(at.get_potential_energy()), "freqs_cm": freqs.round(2).tolist(),
            "d_donor_h": round(float(np.linalg.norm(x[h] - x[donor])), 3), "d_acceptor_h": round(float(np.linalg.norm(x[h] - x[acceptor])), 3)}


def _search(starts):
    """Saddles from [(syms, pos, donor, h, acceptor, held pairs)]: the N_TS lowest held structures of different energy."""
    held = []
    for syms, pos, donor, h, acceptor, pairs in starts:
        e, x = hold(syms, pos, pairs)
        if all(abs(e - o[0]) > 0.01 for o in held):  # eV
            held.append((e, x, syms, donor, h, acceptor))
    out = []
    for e, x, syms, donor, h, acceptor in sorted(held, key=lambda t: t[0])[:N_TS]:
        ts = saddle(syms, x, donor, h, acceptor)
        out.append({"ok": ts is not None, "e_held_ev": e, "donor": donor, "h": h, "acceptor": acceptor, **(ts or {})})
    return out


def _ts_one(name, path):
    import torch

    torch.cuda.empty_cache()
    if path == "beta":
        return _beta_one(name)
    mol = molecule(name)
    starts = []
    for r in sorted((r for r in _read(MIN_CKPT) if r["name"] == name and r["ok"]), key=lambda r: r["e_ev"])[:None if path in ALL_CONF else N_CONF]:
        pos = np.array(r["pos"])
        for donor, hs, acceptor, _ in transfers(mol, path):
            h = min(hs, key=lambda i: np.linalg.norm(pos[i] - pos[acceptor]))
            starts.append((r["syms"], pos, donor, h, acceptor, [(donor, h, 1.40), (acceptor, h, 1.45)]))
    return [{"name": name, "path": path, "step": 1, **o} for o in _search(starts)]


def _beta_one(name):
    """Reactant -> hydride + bound olefin -> alkane + olefin; the highest saddle of each step."""
    from rdkit import Chem

    from run_sevenn_decomp_neb_benchmark import PathResolver, _relax

    mol = molecule(name)
    m = _metal(mol)
    r = min((r for r in _read(MIN_CKPT) if r["name"] == name and r["ok"]), key=lambda r: r["e_ev"])
    syms, pos = r["syms"], np.array(r["pos"])
    donor, hs, _, n_off = transfers(mol, "beta")[0]
    h = min(hs, key=lambda i: np.linalg.norm(pos[i] - pos[m]))
    own = {a.GetIdx() for a in mol.GetAtomWithIdx(donor).GetNeighbors()}
    other = next(b.GetOtherAtomIdx(m) for b in mol.GetAtomWithIdx(m).GetBonds()
                 if b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtomIdx(m) not in own)
    states = [_relax(_atoms(syms, pos), rl._CALC)]
    for steps in ([[(donor, h, 1.5), (m, h, 1.6), (m, n_off, 3.8)], [(donor, h, 2.4), (m, h, 1.55)]],
                  [[(other, h, 1.5), (m, h, 1.65)], [(other, h, 1.10)]]):
        x = states[-1].get_positions()
        for pairs in steps:
            _, x = hold(syms, x, pairs)
        states.append(_relax(_atoms(syms, x), rl._CALC))
    out = []
    for step, (a, b) in enumerate(zip(states, states[1:]), start=1):
        resolver = PathResolver(rl._CALC)
        resolver.e_is = states[0].get_potential_energy()
        points = resolver.resolve(a, b, 0)
        profile = [(p["type"], resolver.rel(p["atoms"])) for p in points]
        for p in sorted((p for p in points if p["type"] != "min"), key=lambda p: -resolver.rel(p["atoms"]))[:1]:
            at = _atoms(syms, p["atoms"].get_positions())
            x = at.get_positions()
            acceptor = m if step == 1 else other
            out.append({"name": name, "path": "beta", "step": step, "ok": p["type"] == "ts", "kind": p["type"], "profile_kcal": profile,
                        "donor": donor, "h": h, "acceptor": acceptor, "syms": syms, "pos": np.round(x, 4).tolist(),
                        "e_ev": float(at.get_potential_energy()), "freqs_cm": _freqs(at).round(2).tolist(),
                        "d_donor_h": round(float(np.linalg.norm(x[h] - x[donor])), 3),
                        "d_acceptor_h": round(float(np.linalg.norm(x[h] - x[acceptor])), 3)})
        if len(points) == 1:
            out.append({"name": name, "path": "beta", "step": step, "ok": False, "kind": "barrierless", "profile_kcal": profile})
    return out


def _irc_one(rec):
    from run_sevenn_decomp_neb_benchmark import PathResolver

    ends, runs = PathResolver(rl._CALC).irc_ends(_atoms(rec["syms"], rec["pos"]))
    d = [(round(float(e.get_distance(rec["donor"], rec["h"])), 2), round(float(e.get_distance(rec["acceptor"], rec["h"])), 2)) for e in ends]
    return [{"name": rec["name"], "path": rec["path"], "step": rec["step"], "e_ev": rec["e_ev"], "irc_runs": runs,
             "ends_e_ev": [float(e.get_potential_energy()) for e in ends], "ends_donor_h_acceptor_h": d}]


def _freq_one(rec):
    return [{**rec, "freqs_cm": _freqs(_atoms(rec["syms"], rec["pos"])).round(2).tolist()}]


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _pool(fn, jobs, path, workers=WORKERS):
    with ProcessPoolExecutor(workers, initializer=rl._init_worker, initargs=(workers,)) as pool, open(path, "a", encoding="utf-8") as fh:
        futs = {pool.submit(fn, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), start=1):
            fh.writelines(json.dumps(o) + "\n" for o in fut.result())
            fh.flush()
            if len(futs) < 20 or k % 10 == 0 or k == len(futs):
                print(f"{k}/{len(futs)}", flush=True)


def lowest(recs, key):
    """{key(record): converged record of the lowest SevenNet energy}."""
    best = {}
    for r in recs:
        if r["ok"] and (key(r) not in best or r["e_ev"] < best[key(r)]["e_ev"]):
            best[key(r)] = r
    return best


def run_reactants():
    done = {(r["name"], r["seed"]) for r in _read(MIN_CKPT)}
    _pool(_reactant_one, [j for j in ((n, s) for n in REACTIONS for s in range(1, N_SEEDS + 1)) if j not in done], MIN_CKPT)


def run_ts():
    done = {(r["name"], r["path"]) for r in _read(TS_CKPT)}
    jobs = [j for j in ((n, p) for n, r in REACTIONS.items() for p in r["paths"]) if j not in done]
    _pool(_ts_one, [j for j in jobs if j[1] != "beta"], TS_CKPT)
    _pool(_ts_one, [j for j in jobs if j[1] == "beta"], TS_CKPT, workers=1)  # the batched NEB does not fit into half of the budget


def run_irc():
    done = {(r["name"], r["path"], r["step"]) for r in _read(IRC_CKPT)}
    low = lowest(_read(TS_CKPT), lambda r: (r["name"], r["path"], r["step"]))
    _pool(_irc_one, [(r,) for k, r in low.items() if k not in done], IRC_CKPT)
    mins = _read(MIN_CKPT)
    have = {r["name"] for r in mins if "freqs_cm" in r}
    todo = [r for n, r in lowest(mins, lambda r: r["name"]).items() if n not in have]
    if todo:  # frequencies of the lowest reactant, written back as a further record
        _pool(_freq_one, [(r,) for r in todo], MIN_CKPT)


def run_energies():
    from ase import Atoms

    recs = [("min", r) for r in _read(MIN_CKPT) if r["ok"]] + [("ts", r) for r in _read(TS_CKPT) if r["ok"]]
    out = [{"kind": k, "name": r["name"], "path": r.get("path"), "step": r.get("step"), "e_ev": r["e_ev"]} for k, r in recs]
    for model in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(model)
        for (_, r), o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1)
            o[model] = float(calc.get_potential_energy(at))
    with open(ENERGY_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def saddle_terms(rec, temp_k):
    """(H(T) - E, S(T)) of a saddle: the imaginary mode is not a vibration, so the share of its stand-in (100 cm-1) is taken out."""
    from ase import units

    from run_neutral_ligand_loss import EV_TO_KCAL, MIN_FREQ_CM, thermal_terms

    h, s = thermal_terms({"symbols": rec["syms"], "pos": rec["pos"]}, np.array(rec["freqs_cm"]).clip(min=0.0), temp_k)
    e, kt = MIN_FREQ_CM * units.invcm, units.kB * temp_k
    n = 1.0 / np.expm1(e / kt)
    return h - EV_TO_KCAL * e * (0.5 + n), s - EV_TO_KCAL * (e * n / temp_k - units.kB * np.log(-np.expm1(-e / kt)))


def run_aggregate():
    from run_neutral_ligand_loss import EV_TO_KCAL, thermal_terms

    react = lowest([r for r in _read(MIN_CKPT) if "freqs_cm" in r], lambda r: r["name"])
    ts = lowest(_read(TS_CKPT), lambda r: (r["name"], r["path"], r["step"]))
    models = [mlip.label(), *rl.OMOL_MODELS]
    e = {m: {} for m in models}
    for r in _read(ENERGY_CKPT):
        k = (r["name"],) if r["kind"] == "min" else (r["name"], r["path"], r["step"])
        for m in models:
            e[m][k] = min(e[m].get(k, np.inf), r["e_ev"] if m == mlip.label() else r[m])
    irc = {(r["name"], r["path"], r["step"]): r for r in _read(IRC_CKPT)}
    out, err_main, err_dg = [], [], []
    for name, ref in REACTIONS.items():
        t = ref["t_k"]
        h0, s0 = thermal_terms({"symbols": react[name]["syms"], "pos": react[name]["pos"]}, np.array(react[name]["freqs_cm"]), t)
        paths = {}
        for (nm, path, step), r in ts.items():
            if nm != name:
                continue
            h, s = saddle_terms(r, t)
            de = {m: (e[m][(nm, path, step)] - e[m][(nm,)]) * EV_TO_KCAL for m in models}
            dh = float(np.median(list(de.values()))) + h - h0
            i = irc.get((nm, path, step), {})
            row = {"step": step, "delta_e": {m: round(v, 1) for m, v in de.items()}, "delta_h": round(dh, 1), "delta_g": round(dh - t * (s - s0), 1),
                   "delta_s_cal": round(1e3 * (s - s0), 1), "imag_cm1": min(r["freqs_cm"]), "d_donor_h": r["d_donor_h"],
                   "d_acceptor_h": r["d_acceptor_h"], "irc_ends_donor_h_acceptor_h": i.get("ends_donor_h_acceptor_h"),
                   "irc_ends_kcal": [round((x - react[name]["e_ev"]) * EV_TO_KCAL, 1) for x in i.get("ends_e_ev", [])]}
            if path not in paths or row["delta_g"] > paths[path]["delta_g"]:  # the higher step of a path
                paths[path] = row
        if not paths:
            print(f"{name}: no saddle found")
            continue
        best = min(paths, key=lambda p: paths[p]["delta_g"])
        dg_ref = ref.get("dg", ref.get("dh", 0.0) - t * ref.get("ds", 0.0) / 1e3)
        err_dg.append(paths[best]["delta_g"] - dg_ref)
        err_main.append(paths[best]["delta_h"] - ref["dh"] if "dh" in ref else err_dg[-1])
        out.append({"name": name, "t_k": t, "measured_delta_h": ref.get("dh"), "measured_delta_g": round(dg_ref, 1), "lowest_path": best, "paths": paths})
        print(f"{name:16s} measured H {ref.get('dh')} G {dg_ref:.1f} | " + "; ".join(
            f"{p}{v['step']} H {v['delta_h']} G {v['delta_g']} E {list(v['delta_e'].values())}" for p, v in paths.items()))
    mae = {"criterion": round(float(np.mean(np.abs(err_main))), 1), "delta_g": round(float(np.mean(np.abs(err_dg))), 1)}
    print(f"{len(err_main)}/{len(REACTIONS)} reactions; mean |error| criterion {mae['criterion']} (limit 5), Delta G {mae['delta_g']}")
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Activation parameters of concerted decompositions, kcal/mol (Delta S in cal/mol/K), "
                                "relative to the lowest reactant conformer; per path the higher step.",
                                "mean_abs_error": mae, "script": "scripts/benchmark/run_concerted_barriers.py"}, "records": out}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["reactants", "ts", "irc", "energies", "aggregate"], required=True)
    {"reactants": run_reactants, "ts": run_ts, "irc": run_irc, "energies": run_energies, "aggregate": run_aggregate}[ap.parse_args().mode]()
