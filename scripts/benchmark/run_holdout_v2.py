"""Filter v2 on the locked held-out set (database/external/literature_holdout_set.json); one use, logged in its `uses`.

The rules and the criterion are those of filter_v2.py (commit in `uses`). This script only supplies the values, with the protocols
of run_literature_matched_series.py, run_neutral_ligand_loss.py and run_metal_reduction.py. Fixed before the run (LOG.md 2026-12-27):

  loss       all compounds with a neutral ligand; judged only for H01 and H03, whose sources give a temperature.
  reduction  every two compounds of a series with the same neutral ligand (H03 BTMSA, H06 PPh3 and PBu3), because the
             permutation test also needs the sign of the pairs with equal outcome.
  beside it  the default criterion with the old flags; the reduction order in H04 and H05 (no neutral ligand); the loss of TMEDA in
             H01 with quintet instead of lowest-spin Fe(II) complexes in MACE-OMol and ORB.
  no result  held, and part of the pairs.

    python scripts/benchmark/run_holdout_v2.py --mode relax                              # main env, GPU, 2 workers
    .venv_mace_orb/Scripts/python scripts/benchmark/run_holdout_v2.py --mode energies    # MACE-OMol, ORB
    python scripts/benchmark/run_holdout_v2.py --mode score
Output: database/mlip/<tag>/derived/holdout_v2.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations_with_replacement

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import filter_v2 as v2  # noqa: E402
import mlip  # noqa: E402
import run_metal_reduction as red  # noqa: E402
import run_neutral_ligand_loss as loss  # noqa: E402

HOLDOUT = os.path.join(mlip.PROJECT_ROOT, "database", "external", "literature_holdout_set.json")
FEATURES = mlip.data_path("_holdout_v2_features_ckpt.jsonl")
FREQS = mlip.data_path("_holdout_v2_freq_ckpt.jsonl")
CONFORMERS = mlip.data_path("_holdout_v2_reduction_ckpt.jsonl")
ENERGIES = mlip.data_path("_holdout_v2_energy_ckpt.jsonl")
GEOMS = mlip.data_path("_holdout_v2_geoms_ckpt.jsonl")  # .venv_mace_orb has no RDKit
OUT_PATH = mlip.derived_path("holdout_v2.json")
TEMP_C = {"H01_Fe_TMEDA": 125.0,  # isothermal TGA, 10.1039/d2ra01338j
          "H03_Ag_diketonate_adducts": 130.0}  # source of [Ag(cod)(hfac)]2, Table 4 of 10.3390/molecules29235705
BESIDE = ("H04_Ag_pyrazolates", "H05_Ag_guanidinate_amidinate")
EV_TO_KCAL = 23.060548
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)

BTMSA, PPH3, PBU3 = "C[Si](C)(C)C8#C([Si](C)(C)C)", "P(c1ccccc1)(c1ccccc1)c1ccccc1", "P(CCCC)(CCCC)CCCC"  # 8: both C of BTMSA on Ag
TBU, CF3, C3F7 = red.TBU, red.CF3, red.C3F7


def _diketonate(a, b, donor="", neutral=""):
    """kappa2, then kappa1 through either O."""
    return [f"{donor}[Ag+]1(<-[O]=C({a})C=C({b})[O-]->1){neutral}",
            *(f"{donor}[Ag+](<-[O-]C({p})=CC(=O){q}){neutral}" for p, q in dict.fromkeys([(a, b), (b, a)]))]


def _ketoiminate(ro, rn, r, neutral):
    """kappa2, then kappa1 through N and through O; ``ro`` and ``rn`` next to O and N, ``r`` on N ("" is H)."""
    h, sub = ("H", "") if not r else ("", f"({r})")
    return [f"[O-]9->[Ag+](<-{neutral})<-[N{h}]{sub}=C({rn})C=C9{ro}",  # 9: the phenyl rings use 1
            f"[Ag+](<-{neutral})<-[N{h}-]{sub}C({rn})=CC(=O){ro}",
            f"[Ag+](<-{neutral})<-[O-]C({ro})=CC({rn})=N{r}"]


def _pyrazoles(r3, r5):
    """Coupled pyrazolyl radicals: N-N (either N) and C4-C4 (4,4'-bi-1H-pyrazole, either N-H)."""
    out = []
    for (a, b), (c, d) in combinations_with_replacement(dict.fromkeys([(r3, r5), (r5, r3)]), 2):
        out.append(f"c1({a})cc({b})nn1-n1nc({d})cc1{c}")
        out.append(f"c1({a})[nH]nc({b})c1-c1c({d})n[nH]c1{c}")
    return out


# held-out name -> (SMILES of the complex, coupled ligand)
IPR = "C(C)C"
REDUCTION = {
    "[Ag(BTMSA)(hfac)]": (_diketonate(CF3, CF3, BTMSA + "->", "<-8"), "hfac-hfac"),
    "[Ag(BTMSA)(fod)]": (_diketonate(TBU, C3F7, BTMSA + "->", "<-8"), "fod-fod"),
    "[Ag(PPh3)(Nthd)]": (_ketoiminate(TBU, TBU, "", PPH3), "Nthd-Nthd"),
    "[Ag(PBu3)(Nthd)]": (_ketoiminate(TBU, TBU, "", PBU3), "Nthd-Nthd"),
    "[Ag(PPh3)(NacacMe)]": (_ketoiminate("C", "C", "C", PPH3), "nacac-nacac"),
    "[Ag(PBu3)(NacacMe)]": (_ketoiminate("C", "C", "C", PBU3), "nacac-nacac"),
    "[Ag(PBu3)(thd)]": (_diketonate(TBU, TBU, neutral="<-" + PBU3), "thd-thd"),
    # beside the criterion: one metal unit as drawn in the set
    "[Ag(3,5-tBu2pz)]3": (None, "tBu2pz-tBu2pz"), "[Ag(3-CF3-5-tBu-pz)]3": (None, "CF3tBupz-CF3tBupz"),
    "[Ag(3,5-(CF3)2pz)]3": (None, "CF32pz-CF32pz"),
    "[Ag(Me2NC(NiPr)2)]3": (None, "Me2guan-Me2guan"), "[Ag(Et2NC(NiPr)2)]3": (None, "Et2guan-Et2guan"),
    "[Ag(iPr2NC(NiPr)2)]3": (None, "iPr2guan-iPr2guan"), "[Ag(iPrNC(Me)NiPr)]2": (None, "amd-amd"),
    "[Ag(tBu-iminopyrrolidinate)]2": (None, "ip-ip"), "[Ag(bicyclic amidinate)]4": (None, "bic-bic"),
}


def _amidines(r):
    return [f"CC(C)N=C({r})N({IPR})N({IPR})C({r})=N{IPR}"]


_IP = ("CC1(C)CCC(=NC(C)(C)C)N1{}", "CC1(C)CCC(N(C(C)(C)C){})=N1")  # coupled through the ring N, the exocyclic N
COUPLED = {  # hfac-hfac, fod-fod and nacac-nacac: energies of run_metal_reduction.py
    "thd-thd": [f"O=C({TBU})C(C(=O){TBU})C(C(=O){TBU})C(=O){TBU}", f"O=C({TBU})C(=C(O){TBU})C(=C(O){TBU})C(=O){TBU}"],
    "Nthd-Nthd": [f"O=C({TBU})C(C(=N){TBU})C(C(=O){TBU})C(=N){TBU}", f"O=C({TBU})C(=C(N){TBU})C(C(=O){TBU})=C(N){TBU}"],
    "tBu2pz-tBu2pz": _pyrazoles(TBU, TBU), "CF3tBupz-CF3tBupz": _pyrazoles(CF3, TBU), "CF32pz-CF32pz": _pyrazoles(CF3, CF3),
    "Me2guan-Me2guan": _amidines("N(C)C"), "Et2guan-Et2guan": _amidines("N(CC)CC"),
    "iPr2guan-iPr2guan": _amidines("N(C(C)C)C(C)C"), "amd-amd": _amidines("C"),
    "ip-ip": [_IP[0].format("N2C(=NC(C)(C)C)CCC2(C)C"), _IP[0].format("N(C(C)(C)C)C2=NC(C)(C)CC2"),
              _IP[1].format("N(C(C)(C)C)C2=NC(C)(C)CC2")],
    "bic-bic": ["CC1(C)CC2CC(C)(C)N=C2N1N1C2=NC(C)(C)CC2CC1(C)C"],
}
STORED = ("hfac-hfac", "fod-fod", "nacac-nacac")


def _lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def records():
    doc = v2._read(HOLDOUT)
    if not doc["uses"]:
        sys.exit("the held-out set is locked: log the use first")
    return doc["records"]


def reactions(recs):
    """[{name, ligand, geoms: [complex, rest, ligand]}] from the relaxed cuts, as run_neutral_ligand_loss.reactions()."""
    feats, out = {o["name"]: o for o in _lines(FEATURES)}, []
    for r in recs:
        f = feats.get(r["name"])
        if f is None or not f["relaxed_geoms"]["mono"]:
            continue
        for ligand, formula in loss.neutral_ligands(f["relax_smiles"]).items():
            for cut in f["relaxed_geoms"]["cuts"]:
                frags = cut.get("frags") or []
                hit = [k for k, g in enumerate(frags) if Counter(g["symbols"]) == formula]
                if hit:
                    out.append({"name": r["name"], "ligand": ligand, "geoms": [f["relaxed_geoms"]["mono"], frags[1 - hit[0]], frags[hit[0]]]})
                    break
            else:
                print(f"  [warn] {r['name']}: no stored cut removes {ligand}")
    return out


def _run(path, fn, jobs, initializer):
    """Runs the jobs on the GPU and appends each result to ``path``."""
    if not jobs:
        return
    with ProcessPoolExecutor(WORKERS, initializer=initializer) as pool, open(path, "a", encoding="utf-8") as fh:
        for n, fut in enumerate(as_completed([pool.submit(fn, *j) for j in jobs]), start=1):
            res = fut.result()
            if res is not None:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
            if n % 10 == 0 or n == len(jobs):
                print(f"  {os.path.basename(path)} {n}/{len(jobs)}", flush=True)


def _embed_side_on(smiles, seed):
    """Start geometry with the alkyne face-on; the embedding of red._relax_one breaks its triple bond."""
    from rdkit import Chem

    from element_physics import find_central_atom_intrinsic
    from hapticity import embed_hapto_3d

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    pos = embed_hapto_3d(mol, find_central_atom_intrinsic(mol)[0], seed)
    return None if pos is None else ([a.GetSymbol() for a in mol.GetAtoms()], pos)


def _relax_side_on(key, smiles, seed):
    return red._relax_one(key, smiles, seed, _embed_side_on)


def _freq(key, geom):
    return dict(zip(("key", "freqs_cm"), loss._freq_one(key, geom)))


def run_relax():
    import run_literature_matched_series as series

    recs = records()
    done = {o["name"] for o in _lines(FEATURES)}
    _run(FEATURES, series._eval_one, [(r["name"], r["geometry_smiles"]) for r in recs if r["name"] not in done], series._init_worker)
    geoms = loss.species(reactions(recs))
    done = {o["key"] for o in _lines(FREQS)}
    _run(FREQS, _freq, [(k, g) for k, g in geoms.items() if k not in done], loss._init_worker)

    drawn = {r["name"]: r["smiles"] for r in recs}
    done = {(o["key"], o["smiles"], o["seed"]) for o in _lines(CONFORMERS)}
    jobs = [(name, s, seed) for name, (smiles, _) in REDUCTION.items() if name in drawn
            for s in smiles or [drawn[name]] for seed in red.SEEDS]
    jobs += [(key, s, seed) for key, smiles in COUPLED.items() for s in smiles for seed in red.SEEDS_COUPLED]
    for fn, side_on in ((red._relax_one, False), (_relax_side_on, True)):
        _run(CONFORMERS, fn, [j for j in jobs if j not in done and ("BTMSA" in j[0]) == side_on], red._init_worker)
    with open(GEOMS, "w", encoding="utf-8") as fh:
        for g in [*geoms.values(), *(_conformer_geom(o) for o in _lines(CONFORMERS) if o["ok"])]:
            fh.write(json.dumps({"key": mlip.geometry_hash(g), "geom": g}) + "\n")


def _conformer_geom(o):
    return {"symbols": o["syms"], "pos": o["pos"], "e_ev": o["e_ev"]}


def run_energies():
    from ase import Atoms

    done = {o["key"] for o in _lines(ENERGIES)}
    todo = {o["key"]: o["geom"] for o in _lines(GEOMS) if o["key"] not in done}
    print(f"{len(todo)} geometries to evaluate", flush=True)
    out = {k: {} for k in todo}
    lowest = [(k, "", 1 + int(Atoms(g["symbols"]).get_atomic_numbers().sum() % 2)) for k, g in todo.items()]
    quintet = [(k, " quintet", 5) for k, g in todo.items() if "Fe" in g["symbols"]]
    for name in loss.OMOL:
        calc = mlip.OmolSinglePoint(name)
        for n, (k, suffix, spin) in enumerate(lowest + quintet, start=1):
            at = Atoms(todo[k]["symbols"], positions=todo[k]["pos"])
            at.info.update(charge=0, spin=spin)
            for c in calc._calcs.values():
                c.reset()  # ASE returns the cached energy if only the spin changes
            out[k][name + suffix] = float(calc.get_potential_energy(at))
            if n % 50 == 0:
                print(f"  {name} {n}/{len(lowest + quintet)}", flush=True)
    with open(ENERGIES, "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"key": k, "e_ev": v}) + "\n" for k, v in out.items())


def loss_records(recs):
    """Loss of every neutral ligand: Delta E per model and T_loss; for Fe also with quintet complexes."""
    freqs = {o["key"]: o["freqs_cm"] for o in _lines(FREQS)}
    energies = {o["key"]: o["e_ev"] for o in _lines(ENERGIES)}
    out = []
    for r in reactions(recs):
        geoms = r.pop("geoms")
        keys = [mlip.geometry_hash(g) for g in geoms]
        f = [freqs[k] for k in keys]

        def result(e):
            de = {m: (v[1] + v[2] - v[0]) * EV_TO_KCAL for m, v in e.items()}
            t = {m: loss.loss_temperature_c(v, lambda t: loss.reaction_terms(geoms, f, t)) for m, v in de.items()}
            med = loss.loss_temperature_c(float(np.median(list(de.values()))), lambda t: loss.reaction_terms(geoms, f, t))
            return {"delta_e_kcal_mol": {m: round(v, 2) for m, v in de.items()}, "t_loss_c": t, "t_loss_median_c": med}

        sevenn = {mlip.label(): [g["e_ev"] for g in geoms]}
        r.update(result({**sevenn, **{m: [energies[k][m] for k in keys] for m in loss.OMOL}}))
        if "Fe" in geoms[0]["symbols"]:
            r["quintet"] = result({**sevenn, **{m: [energies[k].get(m + " quintet", energies[k][m]) for k in keys] for m in loss.OMOL}})
        out.append(r)
    return out


def reduction_energies(recs):
    """{name: {model: 1/2 E(L-L) - E(complex)}} in kcal/mol: reaction B without the terms that are equal for two compounds
    of one metal with the same neutral ligand."""
    energies = {o["key"]: o["e_ev"] for o in _lines(ENERGIES)}
    best = defaultdict(dict)

    def lower(model, key, e):
        best[model][key] = min(e, best[model].get(key, np.inf))

    for o in _lines(red.GEOM_CKPT):
        if o.get("ok") and o["key"] in STORED:
            lower(mlip.label(), o["key"], o["e_ev"])
    for o in _lines(red.ENERGY_CKPT):
        for m in loss.OMOL:
            if o["key"] in STORED:
                lower(m, o["key"], o[m])
    for o in _lines(CONFORMERS):
        if o["ok"]:
            lower(mlip.label(), o["key"], o["e_ev"])
            for m in loss.OMOL:
                lower(m, o["key"], energies[mlip.geometry_hash(_conformer_geom(o))][m])
    return {r["name"]: {m: (0.5 * e[REDUCTION[r["name"]][1]] - e[r["name"]]) * EV_TO_KCAL for m, e in best.items()}
            for r in recs if r["name"] in REDUCTION and all(r["name"] in e and REDUCTION[r["name"]][1] in e for e in best.values())}


def gate_reasons(smiles):
    """The coordination gate of Track 1, called as in run_track1_ablation.py."""
    import tmc_sa_scorer as T
    from element_physics import compute_intrinsic_topology

    return T.evaluate_coord_chem_gate(smiles, 0.0, T.compute_chemical_coord_descriptors(smiles), compute_intrinsic_topology(smiles),
                                      include_design2=True)["reasons"]


def build_rows(recs, temps):
    from element_physics import missing_donor_centers

    feats = {o["name"]: o for o in _lines(FEATURES)}
    t_loss, reduction = defaultdict(dict), reduction_energies(recs)
    losses = loss_records(recs)
    for r in losses:
        t_loss[r["name"]][r["ligand"]] = r["t_loss_median_c"]
    rows = []
    for r in recs:
        f = feats.get(r["name"])
        hold = ["no result"] if f is None or not f["relaxed_geoms"]["mono"] else (
            missing_donor_centers(f["relax_smiles"]) + [f"{d} left the metal" for d in f["mono_detached_donors"]])
        rows.append({"name": r["name"], "series": r["series"], "outcome": r["outcome"], "metal": r["metal"],
                     "gate_reasons": gate_reasons(r["smiles"]), "held": bool(hold), "hold_reasons": hold,
                     "t_loss_c": t_loss[r["name"]], "source_temp_c": temps.get(r["series"]), "reduction": reduction.get(r["name"]),
                     "bde_min_kcal_mol": None if hold else f["bde_min_kcal_mol"],
                     "delta_e_dimer_kcal_mol": None if hold else f["delta_e_dimer_kcal_mol"]})
    return rows, losses


def old_flags(r):
    """The flags of the default criterion: gate, BDE_min < 25, Delta E_dimer < -25 kcal/mol."""
    b, d = r["bde_min_kcal_mol"], r["delta_e_dimer_kcal_mol"]
    return bool(r["gate_reasons"]) or (b is not None and b < 25.0) or (d is not None and d < -25.0)


def fisher(rows, flagged):
    from scipy.stats import fisher_exact

    table = [[sum(flagged(r) for r in rows if r["outcome"] == o), sum(not flagged(r) for r in rows if r["outcome"] == o)]
             for o in ("fail", "work")]
    return {"fail": table[0], "work": table[1], "p_two_sided": float(fisher_exact(table)[1])}


def concordance(rows, key):
    """Share of fail/work pairs where the failure has the lower value (ties 0.5), averaged over the series."""
    per = {}
    for s in sorted({r["series"] for r in rows}):
        d = [w[key] - f[key] for f, w, _, _ in v2.pairs([r for r in rows if r["series"] == s])
             if f[key] is not None and w[key] is not None]
        if d:
            per[s] = float(np.mean([1.0 if x > 0 else 0.5 if x == 0 else 0.0 for x in d]))
    return {"mean": float(np.mean(list(per.values()))) if per else None, "per_series": per}


def score(rows, tier):
    signs = v2.pairs(rows)
    s, p = v2.permutation_p(rows)
    tier_a = [r for r in rows if tier[r["series"]] == "A"]
    beside = []
    for f, w, _, _ in signs:
        if f["series"] in BESIDE:
            d = None if not (f["reduction"] and w["reduction"]) else {m: round(f["reduction"][m] - w["reduction"][m], 2) for m in f["reduction"]}
            beside.append({"fail": f["name"], "work": w["name"], "fail_minus_work_kcal_mol": d})
    return {"criterion": {"S": s, "p": p, "passed": p < 0.05, "pairs": len(signs),
                          **{f"{rule}_{word}": sum(x == sign and used == rule for _, _, x, used in signs)
                             for rule in ("loss", "reduction") for word, sign in (("right", 1), ("wrong", -1))},
                          "held": sum(x == 0 for _, _, x, _ in signs)},
            "compared_pairs": [{"fail": f["name"], "work": w["name"], "right": x == 1, "rule": rule} for f, w, x, rule in signs if x],
            "beside": {"default_criterion_old_flags": fisher(rows, old_flags), "default_criterion_v2": fisher(rows, lambda r: v2.verdict(r)[0] == "warning"),
                       "tier_a": {"S_p": v2.permutation_p(tier_a), "old_flags": fisher(tier_a, old_flags)},
                       "concordance_bde_min": concordance(rows, "bde_min_kcal_mol"),
                       "concordance_delta_e_dimer": concordance(rows, "delta_e_dimer_kcal_mol"),
                       "reduction_without_neutral_ligand": beside,
                       "no_result": [r["name"] for r in rows if r["hold_reasons"] == ["no result"]]}}


def run_score():
    doc = v2._read(HOLDOUT)
    rows, losses = build_rows(records(), TEMP_C)
    result = score(rows, {s: x["tier"] for s, x in doc["series"].items()})
    for r in rows:
        r["verdict"] = v2.verdict(r)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"script": "scripts/benchmark/run_holdout_v2.py", "use": doc["uses"][-1], "models": [mlip.label(), *loss.OMOL],
                                "reduction": "kcal/mol, 1/2 E(L-L) - E(complex); only differences between compounds with one neutral ligand have a meaning"},
                   "result": result, "loss": losses, "records": rows}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    for r in rows:
        print(f"{r['series'][:3]} {r['outcome']} {r['verdict'][0]:7s} T_loss={list(r['t_loss_c'].values())} BDE={r['bde_min_kcal_mol']} "
              f"dEdim={r['delta_e_dimer_kcal_mol']} gate={r['gate_reasons']} hold={r['hold_reasons']} {r['name']}")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "energies", "score"], required=True)
    {"relax": run_relax, "energies": run_energies, "score": run_score}[ap.parse_args().mode]()
