"""Screening of H-transfer decompositions by reaction energy, without barriers (docs/physics_filter_ideas.md, item 13)

The barrier of a step is at least the free energy of its product. A path whose product already lies above the free energy of
activation that a source vessel needs cannot be the way the molecule decomposes: it is exempted. A low product is not a failure,
the path only stays open (barriers are not reliable, run_concerted_barriers.py).

  reactants    N_SEEDS embeddings, SevenNet relaxation; the six complexes of run_concerted_barriers.py are read from its checkpoint
  products     from the lowest reactant the H is moved with restraints, then everything is relaxed freely, so the product is the
               minimum next to the reaction (leaving molecule still attached); N_START nearest H per symmetry class of path
                 ligand  H of a C or N up to three bonds from the metal to the metal-bound atom of another ligand
                 metal   beta-H to the metal
                 own     H three bonds from the metal to the N or O of its own ligand, the C-N or C-O bond breaks (olefin loss)
                 mh      H on the metal to the metal-bound atom of a ligand
  energies     MACE-OMol and ORB single points on the lowest reactant and all products
  thermal      harmonic SevenNet frequencies (modes below 100 cm-1 raised to 100) for each path that could be exempted:
               lowest Delta E of the three models at least LIMIT

Rule: a path is exempted if the lowest Delta G of the three models at T_K is at least LIMIT + MARGIN. LIMIT is the barrier for 1 %
decomposition in a month at 100 C (item 21), MARGIN an allowance for the model error. A path without a product minimum stays open.
A molecule is cleared if all its paths are exempted.

Criteria fixed before the run:
  1  none of the DECOMPOSE molecules (decomposition by H transfer reported) is cleared, and no reported path is exempted
  2  at least one third of the WORKING precursors are cleared; otherwise the screen says too little to be of use

    python scripts/benchmark/run_path_screen.py --mode reactants                        # main env, GPU, 2 workers
    python scripts/benchmark/run_path_screen.py --mode products                         # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_path_screen.py --mode energies  # MACE-OMol, ORB
    python scripts/benchmark/run_path_screen.py --mode thermal                          # main env, GPU, 2 workers
    python scripts/benchmark/run_path_screen.py --mode aggregate
Output: database/mlip/<tag>/derived/path_screen.json
"""
import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
import run_concerted_barriers as cb  # noqa: E402
import run_ligand_redistribution as rl  # noqa: E402

OUT_PATH = mlip.derived_path("path_screen.json")
MIN_CKPT = mlip.data_path("_path_screen_min_ckpt.jsonl")
PRODUCT_CKPT = mlip.data_path("_path_screen_product_ckpt.jsonl")
ENERGY_CKPT = mlip.data_path("_path_screen_energy_ckpt.jsonl")
FREQ_CKPT = mlip.data_path("_path_screen_freq_ckpt.jsonl")
N_SEEDS, N_START = 5, 3
T_K, LIMIT, MARGIN = 373.15, 36.6, 5.0  # kcal/mol

# Reported to decompose by H transfer; "reported": kind and bonds between the metal and the carbon that gives the H, always on a
# ligand bound through C ("via", added after the run: the C-H beside N of the chelates was counted as the reported beta-H)
DECOMPOSE = {
    **{n: {"reported": r} for n, r in (("TiNp4", ("ligand", 1)), ("CpTaNp2Cl2", ("ligand", 1)), ("W(CSiMe3)Np3", ("ligand", 1)),
                                       ("Cp*2TiMe2", ("ligand", 1)), ("Cp*2Hf(CH2Ph)2", ("ligand", 2)), ("Pt[(CH2)3NMe2]2", ("metal", 2)))},
    "Pd[(CH2)3NMe2]2": {"smiles": "C[N]1(C)CCC[Pd]2<-1CCC[N]->2(C)C", "reported": ("metal", 2)},  # 0 C, 10.1021/acs.organomet.4c00186
    "Ni[(CH2)3NMe2]2": {"smiles": "C[N]1(C)CCC[Ni]2<-1CCC[N]->2(C)C", "reported": ("metal", 2)},  # -78 C, same paper
    "Ta(NEt2)5": {"smiles": "CCN(CC)[Ta](N(CC)CC)(N(CC)CC)(N(CC)CC)N(CC)CC", "reported": None},  # imide on heating, US6379748
}
WORKING = {  # precursors of the database (label 1) with alkyl, amide or alkoxide ligands; Ta(NEtMe)5: US6379748
    "TMA": "C[Al](C)C", "GaMe3": "C[Ga](C)C", "InMe3": "C[In](C)C", "GaEt3": "CC[Ga](CC)CC",
    "TDMAT": "CN(C)[Ti](N(C)C)(N(C)C)N(C)C", "TDMAZ": "CN(C)[Zr](N(C)C)(N(C)C)N(C)C", "TDMAH": "CN(C)[Hf](N(C)C)(N(C)C)N(C)C",
    "TEMAZ": "CCN(C)[Zr](N(C)CC)(N(C)CC)N(C)CC", "TEMAH": "CCN(C)[Hf](N(C)CC)(N(C)CC)N(C)CC",
    "Ta(NEtMe)5": "CCN(C)[Ta](N(C)CC)(N(C)CC)(N(C)CC)N(C)CC", "TBTDET": "CCN(CC)[Ta](=NC(C)(C)C)(N(CC)CC)N(CC)CC",
    "BTBMW": "CN(C)[W](=NC(C)(C)C)(=NC(C)(C)C)N(C)C", "TTIP": "CC(C)O[Ti](OC(C)C)(OC(C)C)OC(C)C",
    "Hf(OtBu)4": "CC(C)(C)O[Hf](OC(C)(C)C)(OC(C)(C)C)OC(C)(C)C", "TEOS": "CCO[Si](OCC)(OCC)OCC",
    "DIPAS": "CC(C)N([SiH3])C(C)C", "BTBAS": "CC(C)(C)N[SiH2]NC(C)(C)C", "3DMAS": "CN(C)[SiH](N(C)C)N(C)C",
    "tBuSn(OiPr)3": "CC(C)O[Sn](C(C)(C)C)(OC(C)C)OC(C)C", "As(NMe2)3": "CN(C)[As](N(C)C)N(C)C",
}
SMILES = {**{n: d["smiles"] for n, d in DECOMPOSE.items() if "smiles" in d}, **WORKING}


def molecule(name):
    from rdkit import Chem

    return Chem.AddHs(Chem.MolFromSmiles(SMILES[name])) if name in SMILES else cb.molecule(name)


def paths(mol):
    """{(kind, bonds from the metal to the atom X that gives the H, symmetry class): [(X, [H], acceptor, C-D bond that breaks or None)]}"""
    from rdkit import Chem

    m = cb._metal(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    dist = Chem.GetDistanceMatrix(mol)[m]
    free = Chem.RWMol(mol)
    donors = {a.GetIdx(): mol.GetBondBetweenAtoms(m, a.GetIdx()).GetBondType() for a in mol.GetAtomWithIdx(m).GetNeighbors()}
    for i in donors:
        free.RemoveBond(m, i)
    ligand = {i: k for k, f in enumerate(Chem.GetMolFrags(free)) for i in f}
    accept = [i for i, t in donors.items() if t != Chem.BondType.DATIVE and mol.GetAtomWithIdx(i).GetSymbol() in ("C", "N", "O")]
    out = {}

    def add(kind, x, acceptor, cut=None):
        hs = [a.GetIdx() for a in mol.GetAtomWithIdx(x).GetNeighbors() if a.GetSymbol() == "H"]
        if hs:
            out.setdefault((kind, int(dist[x]), rank[x], rank[acceptor]), []).append((x, hs, acceptor, cut))

    for a in accept:
        add("mh", m, a)
    for atom in mol.GetAtoms():
        x = atom.GetIdx()
        if atom.GetSymbol() not in ("C", "N") or not 1 <= dist[x] <= 3:
            continue
        for a in accept:
            if ligand[a] != ligand[x]:
                add("ligand", x, a)
        if dist[x] == 2:
            add("metal", x, m)
        if dist[x] == 3:
            for c in (b.GetIdx() for b in atom.GetNeighbors() if dist[b.GetIdx()] == 2):
                for d in (b.GetIdx() for b in mol.GetAtomWithIdx(c).GetNeighbors() if b.GetIdx() in accept and b.GetSymbol() in ("N", "O")):
                    add("own", x, d, (c, d))
    return out


def via(mol, x):
    """Element of the metal-bound atom through which X is attached (None for X = metal)."""
    from rdkit import Chem

    m, d = cb._metal(mol), Chem.GetDistanceMatrix(mol)
    return next((a.GetSymbol() for a in mol.GetAtomWithIdx(m).GetNeighbors() if d[x][a.GetIdx()] == d[x][m] - 1), None)


def _reactant_one(name, seed):
    from dimer_search_v2 import relax

    emb = rl._embed(SMILES[name], seed)
    res = emb and relax(emb[0], emb[1], rl._CALC, steps=600, fmax=0.03)
    if not res:
        return [{"name": name, "seed": seed, "ok": False}]
    return [{"name": name, "seed": seed, "ok": True, "syms": emb[0], "pos": np.round(res[1], 4).tolist(), "e_ev": res[0], "fmax": round(res[3], 4)}]


def reactant(name):
    """Lowest SevenNet conformer."""
    return cb.lowest([r for r in cb._read(MIN_CKPT if name in SMILES else cb.MIN_CKPT) if r["name"] == name], lambda r: 0)[0]


def _product_one(name, key):
    from ase.data import atomic_numbers, covalent_radii
    from dimer_search_v2 import relax

    r = reactant(name)
    syms, pos = r["syms"], np.array(r["pos"])
    near = sorted((np.linalg.norm(pos[h] - pos[a]), x, h, a, cut) for x, hs, a, cut in paths(molecule(name))[key] for h in hs)
    out = []
    for _, x, h, a, cut in near[:N_START]:
        form = float(covalent_radii[atomic_numbers[syms[a]]] + covalent_radii[1])
        break_ = float(covalent_radii[atomic_numbers[syms[x]]] + covalent_radii[1])
        cuts = [(*cut, 2.8)] if cut else []
        _, p = cb.hold(syms, pos, [(a, h, 1.25 * form), (x, h, 1.3 * break_)])
        _, p = cb.hold(syms, p, [(a, h, form), (x, h, 2.2 * break_), *cuts])
        res = relax(syms, p, rl._CALC, steps=500, fmax=0.05)
        rec = {"name": name, "key": list(key), "x": x, "h": h, "acceptor": a, "ok": False}
        if res:
            d = [float(np.linalg.norm(res[1][h] - res[1][i])) for i in (x, a)]
            rec.update(d_x_h=round(d[0], 2), d_a_h=round(d[1], 2), e_ev=res[0], fmax=round(res[3], 4), syms=syms, pos=np.round(res[1], 4).tolist(),
                       ok=d[1] < 1.3 * form and d[0] > 1.3 * break_ and res[3] < 0.1)
        out.append(rec)
    return out


def run_reactants():
    done = {(r["name"], r["seed"]) for r in cb._read(MIN_CKPT)}
    cb._pool(_reactant_one, [j for j in ((n, s) for n in SMILES for s in range(1, N_SEEDS + 1)) if j not in done], MIN_CKPT)


def run_products():
    done = {(r["name"], tuple(r["key"])) for r in cb._read(PRODUCT_CKPT)}
    cb._pool(_product_one, [(n, k) for n in (*DECOMPOSE, *WORKING) for k in paths(molecule(n)) if (n, k) not in done], PRODUCT_CKPT)


def run_energies():
    from ase import Atoms

    recs = [(None, reactant(n)) for n in (*DECOMPOSE, *WORKING)] + [(r["key"], r) for r in cb._read(PRODUCT_CKPT) if r["ok"]]
    out = [{"name": r["name"], "key": k, "e_ev": r["e_ev"]} for k, r in recs]
    for model in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(model)
        for (_, r), o in zip(recs, out):
            at = Atoms(r["syms"], positions=r["pos"])
            at.info.update(charge=0, spin=1)
            o[model] = float(calc.get_potential_energy(at))
    with open(ENERGY_CKPT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def delta_e():
    """{(name, key): {model: lowest Delta E of the path}} (kcal/mol), and per path the product of the lowest SevenNet energy."""
    from run_neutral_ligand_loss import EV_TO_KCAL

    recs = cb._read(ENERGY_CKPT)
    ref = {r["name"]: r for r in recs if r["key"] is None}
    cols = {mlip.label(): "e_ev", **{m: m for m in rl.OMOL_MODELS}}
    out = {}
    for r in recs:
        if r["key"] is not None:
            d = out.setdefault((r["name"], tuple(r["key"])), dict.fromkeys(cols, np.inf))
            for m, c in cols.items():
                d[m] = min(d[m], (r[c] - ref[r["name"]][c]) * EV_TO_KCAL)
    return out, cb.lowest(cb._read(PRODUCT_CKPT), lambda r: (r["name"], tuple(r["key"])))


def _freq_one(rec):
    return [{"name": rec["name"], "key": rec.get("key"), "freqs_cm": cb._freqs(cb._atoms(rec["syms"], rec["pos"])).round(2).tolist()}]


def run_thermal():
    de, low = delta_e()
    done = {(r["name"], tuple(r["key"] or ())) for r in cb._read(FREQ_CKPT)}
    keys = [k for k, d in de.items() if min(d.values()) >= LIMIT]
    recs = [{k: v for k, v in reactant(n).items() if k != "key"} for n in sorted({n for n, _ in keys})] + [low[k] for k in keys]
    cb._pool(_freq_one, [(r,) for r in recs if (r["name"], tuple(r.get("key") or ())) not in done], FREQ_CKPT)


def run_aggregate():
    from run_neutral_ligand_loss import thermal_terms

    de, low = delta_e()
    freq = {(r["name"], tuple(r["key"] or ())): r["freqs_cm"] for r in cb._read(FREQ_CKPT)}

    def g_corr(rec, key):
        h, s = thermal_terms({"symbols": rec["syms"], "pos": rec["pos"]}, np.array(freq[(rec["name"], key)]), T_K)
        return h - T_K * s

    out = []
    for name in (*DECOMPOSE, *WORKING):
        rows, mol = [], molecule(name)
        for key, places in paths(mol).items():
            row = {"kind": key[0], "bonds_to_metal": key[1], "via": via(mol, places[0][0]), "delta_e": None, "delta_g_lowest": None, "exempted": False}
            if (name, key) in de:
                d = de[(name, key)]
                row["delta_e"] = {m: round(v, 1) for m, v in d.items()}
                if (name, key) in freq:
                    g = min(d.values()) + g_corr(low[(name, key)], key) - g_corr(reactant(name), ())
                    row.update(delta_g_lowest=round(g, 1), exempted=bool(g >= LIMIT + MARGIN))
            rows.append(row)
        rec = {"name": name, "set": "decompose" if name in DECOMPOSE else "working", "cleared": all(r["exempted"] for r in rows), "paths": rows}
        if name in DECOMPOSE:
            rec["reported"] = DECOMPOSE[name]["reported"]
            rec["reported_exempted"] = any(r["exempted"] for r in rows if (r["kind"], r["bonds_to_metal"]) == rec["reported"] and r["via"] == "C")
        out.append(rec)
        found = [min(r["delta_e"].values()) for r in rows if r["delta_e"]]
        print(f"{name:18s} {rec['set']:9s} paths {len(rows):2d} exempted {sum(r['exempted'] for r in rows):2d} no product {sum(r['delta_e'] is None for r in rows):2d}"
              f" lowest dE {min(found, default=np.nan):6.1f} cleared {rec['cleared']}")
    work = [r for r in out if r["set"] == "working"]
    summary = {"decompose_cleared": [r["name"] for r in out if r["set"] == "decompose" and r["cleared"]],
               "reported_path_exempted": [r["name"] for r in out if r.get("reported_exempted")],
               "working_cleared": [r["name"] for r in work if r["cleared"]], "n_working": len(work)}
    summary["criterion_1"] = not summary["decompose_cleared"] and not summary["reported_path_exempted"]
    summary["criterion_2"] = 3 * len(summary["working_cleared"]) >= len(work)
    print(json.dumps(summary, indent=1))
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "H-transfer paths exempted by the free energy of their product, kcal/mol.", "t_k": T_K, "limit": LIMIT,
                                "margin": MARGIN, "summary": summary, "script": "scripts/benchmark/run_path_screen.py"}, "records": out}, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["reactants", "products", "energies", "thermal", "aggregate"], required=True)
    {"reactants": run_reactants, "products": run_products, "energies": run_energies, "thermal": run_thermal,
     "aggregate": run_aggregate}[ap.parse_args().mode]()
