#!/usr/bin/env python3
"""Does a CREST conformer search find a lower structure than the stored monomer geometry?

The stored monomer (feature records, ``relaxed_geoms``) is one relaxation from one start geometry. Here CREST
(iMTD-GC, GFN-FF, --quick) searches conformers from the stored structure, and up to N_CAND of them are optimized with
each of two methods: g-xTB and the active SevenNet model. The stored structure is optimized with the same method and
the same convergence, so

    dE = E(lowest CREST conformer) - E(stored structure)      kcal/mol, negative = CREST found a lower structure

A conformer counts only if it has the bonds of the stored structure. A search directly on g-xTB or SevenNet is not
practical (about 1e5 gradients per molecule), so both methods share the GFN-FF candidates.

Criterion fixed before the run: a structure is "better" when dE < -THRESHOLD in the method that optimized it.

Sample: closed-shell precursors with MIN_ATOMS to MAX_ATOMS atoms and at least MIN_ROTORS rotors, at most PER_ELEMENT
per center element (most rotors first).

CREST and xtb are Linux binaries and run in WSL (``~/.local/bin/crest``, ``~/opt/gxtb/bin/xtb``).

    python scripts/benchmark/run_crest_conformers.py --mode search      # CPU, CREST in WSL
    python scripts/benchmark/run_crest_conformers.py --mode gxtb        # CPU, xtb --gxtb in WSL
    python scripts/benchmark/run_crest_conformers.py --mode mlip        # GPU, 1 process, batched (torch-sim)
    python scripts/benchmark/run_crest_conformers.py --mode gxtb        # again: the SevenNet minimum with g-xTB
    python scripts/benchmark/run_crest_conformers.py --mode mlip        # again: the g-xTB minimum with SevenNet
    python scripts/benchmark/run_crest_conformers.py --mode aggregate
Output: database/mlip/<tag>/derived/crest_conformers.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from ase.data import covalent_radii
from ase.symbols import symbols2numbers
from rdkit import Chem

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402

OUT_PATH = mlip.derived_path("crest_conformers.json")
MLIP_CKPT = mlip.data_path("_crest_conformers_ckpt.jsonl")
MIN_ATOMS, MAX_ATOMS, MIN_ROTORS, PER_ELEMENT = 20, 60, 2, 2
# Open-shell centers: the methods would need a spin state. Ni(acac)2 is high-spin, the other Ni(II) are square planar.
OPEN_SHELL = {"Co", "Fe", "Mn", "V", "Er", "Gd", "Yb"}
OPEN_SHELL_IDS = {"EXT-ALD-059", "EXP_20", "EXT-ALD-062", "EXT-ALD-093"}  # Ni(acac)2 and the Cu(II) complexes
LIGAND_ELEMENTS = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
N_CAND = 60  # half the lowest in GFN-FF, half evenly spaced over the rest (the GFN-FF order is rough)
N_FULL = 10  # SevenNet: candidates relaxed to FMAX after PRE_STEPS steps for all
PRE_STEPS, FMAX, MAX_STEPS = 40, 0.01, 1000  # units: LBFGS steps, eV/A
THRESHOLD = 1.0  # units: kcal/mol
EV_TO_KCAL, HARTREE_TO_KCAL = 23.060548, 627.509474
DISTRO, WSL_DIR = "Ubuntu-24.04", "precursor_crest/runs"
SEARCH_JOBS, SEARCH_THREADS, GXTB_JOBS = 3, 3, 9  # leaves 3 of 12 threads to the desktop
BATCH_ATOMS = 600  # about 2.3 GB; one structure at a time takes 6 to 17 times longer


def _read(name):
    with open(mlip.data_path(name), encoding="utf-8") as fh:
        return json.load(fh)


def _symmetric_top(atom, other):
    """CH3, CF3, C(CH3)3, ...: rotation about the bond atom-other gives the same conformer."""
    subs = [n for n in atom.GetNeighbors() if n.GetIdx() != other.GetIdx()]
    return len(subs) + atom.GetTotalNumHs() == 3 and (
        not subs or (len(subs) == 3 and len({(n.GetSymbol(), n.GetDegree(), n.GetTotalNumHs()) for n in subs}) == 1 and subs[0].GetDegree() == 1))


def rotors(smiles):
    """Single, non-ring, non-dative bonds whose rotation gives another conformer."""
    mol, n = Chem.RWMol(Chem.MolFromSmiles(smiles)), 0
    dative = [b.GetIdx() for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DATIVE]
    for i in dative:  # ring perception ignores dative bonds, so a chelate ring would count as rotors
        mol.GetBondWithIdx(i).SetBondType(Chem.BondType.SINGLE)
    Chem.FastFindRings(mol)
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() == Chem.BondType.SINGLE and b.GetIdx() not in dative and not b.IsInRing() and a1.GetDegree() > 1 and a2.GetDegree() > 1:
            n += not (_symmetric_top(a1, a2) or _symmetric_top(a2, a1))
    return n


def sample():
    pool = {}
    for name in ("features_phase2_55.json", "features_expanded_elements_75.json", "features_patent_expansion_49.json",
                 "features_db_backfill_74.json"):
        data = _read(name)
        for r in data.get("features") or data["records"]:
            if (r.get("target_type") or "precursor").lower() == "precursor":
                pool[r["id"]] = r
    for r in _read("hapto_dative_sevenn.json")["records"]:  # overrides the eta1 records
        if r["id"] in pool:
            pool[r["id"]] = r
    by_element, seen = {}, set()
    for r in sorted(pool.values(), key=lambda r: (-rotors(r["relax_smiles"]), r["id"])):
        n, key = len(r["relaxed_geoms"]["mono"]["symbols"]), Chem.CanonSmiles(r["relax_smiles"])
        if (r["center_atom"] in OPEN_SHELL or r["id"] in OPEN_SHELL_IDS or not MIN_ATOMS <= n <= MAX_ATOMS
                or rotors(r["relax_smiles"]) < MIN_ROTORS or key in seen):
            continue
        seen.add(key)
        by_element.setdefault(r["center_atom"], []).append(r)
    return [r for el in sorted(by_element) for r in by_element[el][:PER_ELEMENT]]


def same_bonds(symbols, ref, pos):
    """Every bond of ``ref`` is kept in ``pos`` and none is added. Contacts between a metal and H (agostic) are ignored,
    and a short contact of a center atom across one atom (Pb...Si in Pb-N-Si) is not a new bond."""
    z = np.array(symbols2numbers(symbols))
    r_sum = covalent_radii[z][:, None] + covalent_radii[z][None, :]
    h = z == 1
    skip = (h[:, None] & (r_sum > 1.6)) | (h[None, :] & (r_sum > 1.6))  # units: A; H with an atom larger than Si
    q0, q = (np.linalg.norm(p[:, None] - p[None, :], axis=-1) / r_sum for p in (np.asarray(ref), np.asarray(pos)))
    graph = ((q0 < 1.25) & ~skip & ~np.eye(len(z), dtype=bool)).astype(int)
    center = ~np.isin(symbols, LIGAND_ELEMENTS)
    across = (graph @ graph > 0) & (center[:, None] != center[None, :])
    iu = np.triu_indices(len(z), 1)
    bonded, q, skip, across = graph[iu] > 0, q[iu], skip[iu], across[iu]
    return bool(np.all(q[bonded] < 1.35) and np.all(q[~bonded & ~skip & ~across] > 1.15))


def pick(n, n_max=N_CAND):
    """Indices of the candidates among ``n`` conformers sorted by GFN-FF energy."""
    if n <= n_max:
        return list(range(n))
    low = n_max // 2
    return list(range(low)) + sorted({int(i) for i in np.linspace(low, n - 1, n_max - low).round()})


def _wsl(script, timeout):
    return subprocess.run(["wsl.exe", "-d", DISTRO, "--", "bash", "-l", "-s"], input=script.encode(), capture_output=True,
                          timeout=timeout).stdout.decode("utf-8", "replace").strip()


def _wsl_root():
    home = _wsl("echo $HOME", 60).splitlines()[-1]
    return rf"\\wsl.localhost\{DISTRO}" + f"{home}/{WSL_DIR}".replace("/", "\\")


def _write_xyz(path, symbols, pos):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        fh.write(f"{len(symbols)}\n\n" + "".join("%s %.6f %.6f %.6f\n" % (s, *p) for s, p in zip(symbols, pos)))


def _read_xyz(path):
    """[(comment, positions)] of a (multi-)xyz file."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    n = int(lines[0])
    return [(lines[i + 1], np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[i + 2:i + 2 + n]]))
            for i in range(0, len(lines) - n - 1, n + 2)]


def conformers(root, rec):
    """Candidate positions from the CREST ensemble that keep the bonds of the stored structure."""
    mono = rec["relaxed_geoms"]["mono"]
    ens = [p for _, p in _read_xyz(os.path.join(root, rec["id"], "crest_conformers.xyz"))]
    kept = [p for p in ens if same_bonds(mono["symbols"], mono["pos"], p)]
    return len(ens), len(kept), [kept[i] for i in pick(len(kept))]


def run_search(recs):
    root = _wsl_root()

    def one(rec):
        d = os.path.join(root, rec["id"])
        if os.path.exists(os.path.join(d, "done")):
            return rec, "stored"
        _write_xyz(os.path.join(d, "in.xyz"), rec["relaxed_geoms"]["mono"]["symbols"], rec["relaxed_geoms"]["mono"]["pos"])
        run = f"timeout 1200 nice crest in.xyz --imtdgc --gfnff --quick -T {SEARCH_THREADS}"
        # GFN-FF may count an M-L contact differently than the stored structure, and CREST then stops; conformers()
        # checks the bonds anyway, so the search is repeated without the topology check
        return rec, _wsl(f"cd ~/{WSL_DIR}/{rec['id']} && S=$SECONDS; {run} > crest.out 2>&1 </dev/null; rc=$?; "
                         f"grep -q 'Change in topology' crest.out && {{ {run} --noreftopo > crest.out 2>&1 </dev/null; rc=$?; }}; "
                         "grep -q 'CREST terminated normally' crest.out && echo $((SECONDS-S)) > done; "
                         "echo rc=$rc $((SECONDS-S))s $(grep -c energy= crest_conformers.xyz) conformers", 1500)

    with ThreadPoolExecutor(SEARCH_JOBS) as pool:
        for i, fut in enumerate(as_completed([pool.submit(one, r) for r in recs]), 1):
            rec, msg = fut.result()
            print(f"[{i:02d}/{len(recs)}] {rec['id']} {rec['name'][:28]} {msg}", flush=True)


def run_gxtb(recs):
    """g-xTB optimization of the stored structure (ref), of every candidate (c00, c01, ...) and, once it exists, of the
    lowest SevenNet conformer (mlip)."""
    root, relaxed = _wsl_root(), _read_ckpt()
    jobs = []
    for rec in recs:
        if not os.path.exists(os.path.join(root, rec["id"], "done")):
            continue
        mono = rec["relaxed_geoms"]["mono"]
        starts = [("ref", mono["pos"])] + [(f"c{i:02d}", p) for i, p in enumerate(conformers(root, rec)[2])]
        low = _lowest(mono, relaxed[rec["id"]]["runs"]) if rec["id"] in relaxed else None
        if low is not None:
            starts.append(("mlip", low["pos"]))
        for name, pos in starts:
            d = os.path.join(root, rec["id"], "gxtb", name)
            if not os.path.exists(os.path.join(d, "xtbopt.xyz")):
                _write_xyz(os.path.join(d, "in.xyz"), mono["symbols"], pos)
                jobs.append(f"{rec['id']}/gxtb/{name}")
    print(f"{len(jobs)} optimizations", flush=True)
    script = (f"cd ~/{WSL_DIR}; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_STACKSIZE=2G; ulimit -s unlimited 2>/dev/null\n"
              f"xargs -P {GXTB_JOBS} -I{{}} sh -c 'cd {{}} && timeout 600 nice ~/opt/gxtb/bin/xtb in.xyz --gxtb --opt tight > opt.out 2>&1 </dev/null' <<'E'\n"
              + "\n".join(jobs) + "\nE\n")
    t0 = time.time()
    _wsl(script, None)
    print(f"done in {time.time() - t0:.0f} s")


def gxtb_results(root, rec):
    """{name: (energy [Eh], positions)} of the converged g-xTB optimizations."""
    out, base = {}, os.path.join(root, rec["id"], "gxtb")
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        path = os.path.join(base, name, "opt.out")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            if "GEOMETRY OPTIMIZATION CONVERGED" not in fh.read():
                continue
        comment, pos = _read_xyz(os.path.join(base, name, "xtbopt.xyz"))[-1]
        out[name] = (float(comment.split("energy:")[1].split()[0]), pos)
    return out


def _batch_model():
    """The active SevenNet model behind the torch-sim interface."""
    os.environ["TORCHDYNAMO_DISABLE"] = "1"  # the neighbor list is compiled otherwise, which needs triton (not on Windows)
    import torch
    from sevenn.torchsim import SevenNetModel

    torch.cuda.set_per_process_memory_fraction(0.6)  # a full GPU spills to host memory on Windows (CLAUDE.md)
    return SevenNetModel(model=mlip.make_calculator().model, modal=mlip.MODELS[mlip.ACTIVE]["calc"].get("modal"), device="cuda")


def relax_batch(model, symbols, positions, steps):
    """LBFGS of several structures of one molecule: [(energy [eV], positions, fmax [eV/A])]."""
    import torch
    import torch_sim as ts
    from ase import Atoms

    out, size = [], max(1, BATCH_ATOMS // len(symbols))
    for k in range(0, len(positions), size):
        torch.cuda.empty_cache()
        atoms = [Atoms(symbols, positions=np.asarray(p) - np.mean(p, axis=0) + 25.0, cell=[50.0] * 3, pbc=False) for p in positions[k:k + size]]
        state = ts.optimize(atoms, model, optimizer=ts.Optimizer.lbfgs, max_steps=steps,
                            convergence_fn=ts.generate_force_convergence_fn(force_tol=FMAX, include_cell_forces=False))
        final = model(state)
        x, f = (t.detach().cpu().numpy().reshape(len(atoms), len(symbols), 3).astype(float) for t in (state.positions, final["forces"]))
        out += [(float(e), x[i], float(np.linalg.norm(f[i], axis=1).max())) for i, e in enumerate(final["energy"].detach().cpu())]
    return out


def _relax_mlip(model, rec_id, symbols, stored, cands, gxtb_best):
    """Relax the stored structure and the N_FULL lowest candidates after a short relaxation (``cands``), and the g-xTB
    minimum (``gxtb_best``); either may be None."""
    t0 = time.time()
    starts = [("gxtb", gxtb_best)] if gxtb_best is not None else []
    if cands is not None:
        pre = relax_batch(model, symbols, cands, PRE_STEPS) if cands else []
        order = sorted(range(len(pre)), key=lambda i: pre[i][0])
        starts += [("ref", stored)] + [(f"c{i:02d}", pre[i][1]) for i in order[:N_FULL]]
    runs = {name: {"e_ev": e, "fmax": round(fmax, 4), "pos": np.round(x, 4).tolist()}
            for (name, _), (e, x, fmax) in zip(starts, relax_batch(model, symbols, [p for _, p in starts], MAX_STEPS))}
    return {"id": rec_id, "runs": runs, "elapsed_s": round(time.time() - t0, 1)}


def _lowest(mono, runs):
    """The lowest run that started from a CREST conformer and kept the bonds of the stored structure."""
    return min((v for k, v in runs.items() if k != "ref" and same_bonds(mono["symbols"], mono["pos"], v["pos"])),
               key=lambda v: v["e_ev"], default=None)


def _read_ckpt():
    """{id: record}; the runs of several passes over one molecule are merged."""
    out = {}
    if os.path.exists(MLIP_CKPT):
        with open(MLIP_CKPT, encoding="utf-8") as fh:
            for r in map(json.loads, filter(str.strip, fh)):
                out.setdefault(r["id"], {"runs": {}})["runs"].update(r["runs"])
    return out


def run_mlip(recs):
    root, done, model = _wsl_root(), _read_ckpt(), _batch_model()
    for i, rec in enumerate(recs, 1):
        if not os.path.exists(os.path.join(root, rec["id"], "done")):
            continue
        mono, runs = rec["relaxed_geoms"]["mono"], done.get(rec["id"], {"runs": {}})["runs"]
        low = [] if "gxtb" in runs else [v for k, v in gxtb_results(root, rec).items()
                                         if k not in ("ref", "mlip") and same_bonds(mono["symbols"], mono["pos"], v[1])]
        cands = None if "ref" in runs else conformers(root, rec)[2]
        if not low and cands is None:
            continue
        r = _relax_mlip(model, rec["id"], mono["symbols"], np.array(mono["pos"]), cands, min(low, key=lambda v: v[0])[1] if low else None)
        with open(MLIP_CKPT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        runs = {**runs, **r["runs"]}
        e = {k: (v["e_ev"] - runs["ref"]["e_ev"]) * EV_TO_KCAL for k, v in runs.items() if same_bonds(mono["symbols"], mono["pos"], v["pos"])}
        print(f"[{i:02d}/{len(recs)}] {r['id']} " + (f"lowest {min(e, key=e.get)} {min(e.values()):.2f} kcal/mol, " if e else "no run kept its bonds, ")
              + f"max fmax {max(v['fmax'] for v in r['runs'].values()):.3f}, {r['elapsed_s']} s", flush=True)


def rmsd(symbols, a, b):
    """Heavy-atom RMSD [A] after superposition; equivalent atoms are not permuted, so it is an upper limit."""
    from ase import Atoms
    from ase.build import minimize_rotation_and_translation

    heavy = [i for i, s in enumerate(symbols) if s != "H"]
    x, y = (Atoms([symbols[i] for i in heavy], positions=np.asarray(p)[heavy]) for p in (a, b))
    minimize_rotation_and_translation(x, y)
    return round(float(np.sqrt(((x.positions - y.positions) ** 2).sum(1).mean())), 3)


def compare(symbols, stored, runs):
    """dE of the lowest CREST conformer against ``ref``; ``runs``: {name: (energy [kcal/mol], positions)}."""
    if "ref" not in runs:
        return {"status": "reference not converged"}
    if not same_bonds(symbols, stored, runs["ref"][1]):
        return {"status": "reference changed its bonds"}
    ok = {k: v for k, v in runs.items() if k != "ref" and same_bonds(symbols, stored, v[1])}
    if not ok:
        return {"status": "no conformer with the stored bonds"}
    low = min(ok, key=lambda k: ok[k][0])
    return {"status": "ok", "de_kcal_mol": round(ok[low][0] - runs["ref"][0], 3), "lowest": low, "n_optimized": len(ok),
            "n_changed_bonds": len(runs) - 1 - len(ok), "rmsd_heavy_ang": rmsd(symbols, runs["ref"][1], ok[low][1]),
            "pos": np.round(ok[low][1], 4).tolist()}


def run_aggregate(recs):
    root, relaxed, out = _wsl_root(), _read_ckpt(), []
    for rec in recs:
        mono = rec["relaxed_geoms"]["mono"]
        r = {"id": rec["id"], "name": rec["name"], "center_atom": rec["center_atom"], "smiles": rec["relax_smiles"],
             "n_atoms": len(mono["symbols"]), "n_rotors": rotors(rec["relax_smiles"]), "symbols": mono["symbols"]}
        out.append(r)
        done = os.path.join(root, rec["id"], "done")
        if not os.path.exists(done):
            r["status"] = "CREST did not finish"
            continue
        r["n_crest"], r["n_crest_same_bonds"], _ = conformers(root, rec)
        with open(done) as fh:
            r["crest_s"] = int(fh.read())
        r["gxtb"] = compare(mono["symbols"], mono["pos"], {k: (e * HARTREE_TO_KCAL, p) for k, (e, p) in gxtb_results(root, rec).items()})
        if rec["id"] in relaxed:
            runs = {k: v for k, v in relaxed[rec["id"]]["runs"].items() if v["fmax"] <= 1.5 * FMAX}  # float32 noise at convergence
            r["mlip"] = compare(mono["symbols"], mono["pos"], {k: (v["e_ev"] * EV_TO_KCAL, v["pos"]) for k, v in runs.items()})
            if "ref" in runs:
                r["mlip"]["stored_minus_ref_kcal_mol"] = round((mono["e_ev"] - runs["ref"]["e_ev"]) * EV_TO_KCAL, 3)
            if "ref" in runs and "gxtb" in runs and same_bonds(mono["symbols"], mono["pos"], runs["gxtb"]["pos"]):
                r["mlip"]["de_from_gxtb_minimum_kcal_mol"] = round((runs["gxtb"]["e_ev"] - runs["ref"]["e_ev"]) * EV_TO_KCAL, 3)
    summary = {}
    for m in ("gxtb", "mlip"):
        de = np.array([r[m]["de_kcal_mol"] for r in out if r.get(m, {}).get("status") == "ok"])
        if len(de):
            summary[m] = {"n": len(de), "n_better": int((de < -THRESHOLD).sum()), "n_same": int((abs(de) <= THRESHOLD).sum()),
                          "n_worse": int((de > THRESHOLD).sum()), "de_median": round(float(np.median(de)), 3), "de_min": round(float(de.min()), 3)}
    both = [(r["gxtb"]["de_kcal_mol"], r["mlip"]["de_kcal_mol"]) for r in out
            if r.get("gxtb", {}).get("status") == r.get("mlip", {}).get("status") == "ok"]
    summary["both"] = {"n": len(both), "n_better_in_both": sum(max(x) < -THRESHOLD for x in both)}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"script": "scripts/benchmark/run_crest_conformers.py", "mlip": mlip.ACTIVE,
                                "crest": "3.1.0, --imtdgc --gfnff --quick", "gxtb": "xtb 6.7.1 g-xTB v2.0.1, --opt tight",
                                "mlip_fmax_ev_ang": FMAX, "threshold_kcal_mol": THRESHOLD, "n_candidates": N_CAND},
                   "summary": summary, "records": out}, fh, indent=1, ensure_ascii=False)
    for r in out:
        print(f"{r['id']:12s} {r['name'][:26]:26s} n={r['n_atoms']:2d} rot={r['n_rotors']:2d} crest={r.get('n_crest', '-')}/{r.get('n_crest_same_bonds', '-')} "
              + " | ".join(f"{m} " + (f"{x['de_kcal_mol']:7.2f} ({x['lowest']}, {x['rmsd_heavy_ang']:.2f} A, {x['n_changed_bonds']} changed)"
                                      if x["status"] == "ok" else x["status"]) for m in ("gxtb", "mlip") if (x := r.get(m))) + r.get("status", ""))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["sample", "search", "gxtb", "mlip", "aggregate"])
    ap.add_argument("--ids", nargs="*", help="only these precursors")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    recs = [r for r in sample() if not args.ids or r["id"] in args.ids]
    if args.mode == "sample":
        for r in recs:
            print(r["id"], r["center_atom"], len(r["relaxed_geoms"]["mono"]["symbols"]), rotors(r["relax_smiles"]), r["name"], sep=" | ")
        print(len(recs))
    else:
        {"search": run_search, "gxtb": run_gxtb, "mlip": run_mlip, "aggregate": run_aggregate}[args.mode](recs)


if __name__ == "__main__":
    main()
