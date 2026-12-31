"""Barrier of the reaction with water as a stand-in for the surface reaction (docs/physics_filter_ideas.md, item 18): trial with six compounds, extension to twelve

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
  thermal     harmonic SevenNet + D3 frequencies, ideal gas at 1 bar, quasi-RRHO entropy of Grimme (100 cm-1). Until
              2026-12-30 modes below 100 cm-1 were raised to 100 cm-1; changed at the request of the user before any result of the test of
              LIMIT, no verdict changes. The old value is kept as delta_g_*_raised (judged model)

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

Extension to the other 8 pairs that the rule "a beta-diketonate does not react with water" cannot decide (EXTENSION: 4 failed, 8 working
compounds of Ti, Er, Fe and Ni). Fixed before any of their barriers was calculated (2026-12-29):
  3  Delta G‡ of the working compound lies at least MARGIN below that of the failed one in at least 6 of the 8 pairs, SevenNet + D3
  -  Fe and Ni: SevenNet does not know the spin, so such a pair is right only if MACE-OMol and ORB (lowest of the possible spins) agree
  -  T is the middle of the range reported for the working partner. A pair with a compound for which no saddle is found is not right
  -  two kinds of ligands, Ti(CpMe5)(OMe)3: the higher of the two barriers counts, because the film needs all ligands to leave (as in
     run_water_hydrolysis.py); the lower one is reported ("easiest")
  -  N_NEB bands per conformer and kind of ligand (2 in the trial); Sella from the highest image, from the midpoints only if that fails
  -  X are the atoms bound to the metal in the SMILES (by distance, the CH3 carbons of Ti(NMe2)4 would count). Same compound: bonds inside the ligands
     unchanged and every other ligand still on the metal, because a ring or a chelate may slip when it takes up H. Both leave the trial unchanged
Added after neb had given no valid saddle for Fe(tBu2amd)2 and Ni(tBu2amd)2, criterion 3 unchanged, for all twelve compounds:
  path        the same bands down to PATH_FMAX, then Sella from the highest image along the band instead of along the H transfer. In the
              amidinates the highest point is the opening of the chelate while water comes in, H still on O, and the H transfer after it is
              downhill, so no saddle joins water and products directly. A saddle at the top of such a band (within 1 kcal/mol and 0.3 A
              in O-H, X-H and M-O) is valid if one end of its IRC is the water side: the band itself leads on to the products below it.
              The lowest valid saddle of both searches counts
Changed at the request of the user after Fe(tBu2amd)2 had no valid saddle in either search, before any Er result was read: a WORKING
compound without a valid saddle is no longer "not right". The highest image of its lowest converged path band is an upper limit of the
barrier and is compared instead, with the largest thermal term (Delta G‡ - Delta E‡) of the saddles found at that temperature. An upper
limit can show that a barrier is low, never that it is high, so a FAILED compound without a saddle still makes its pair not right.
The other conditions stay (MARGIN; MACE-OMol and ORB for Fe and Ni). The count by the old rule is reported beside the new one
Added after the first Er result (no saddle for Er(tBu2amd)3 and Er(NMe2CHCOtBu)3), criterion 3 unchanged:
  whole       neb and path drop a start if the water reacts at once when it is put beside the metal (6 of 10 of Er(tBu2amd)3, the lowest ones)
              or if H goes back to O (all 49 of Er(NMe2CHCOtBu)3). For the compounds with dropped starts (DROPPED) the band runs over the whole
              path: water outside the ligands (M-O above OUTSIDE), products with the ligand pulled off if needed. N_WHOLE images, climbing, Sella
              along the band from every maximum that can be the highest point, one imaginary mode of any size (water between ligands moves at
              50 to 80 cm-1), both sides relaxed: O further out on one, further in or H transferred on the other. The highest saddle of a
              path is its barrier, the lowest path counts and replaces the saddles of the other searches, which begin inside the ligands.
              A path with a maximum that may lie above the saddles found but gives none itself is dropped (corrected on 2026-12-30: one path
              of Er(NMe2CHCOtBu)3 had been accepted without a saddle for its H transfer).
              A path of which the highest saddle has H on the same side at both ends (water on its way in) says nothing about the H transfer: with a
              Cp ligand H can go from O to C between two images, without a maximum. Such a saddle counts only if the H transfer is
              downhill (neb had a start of this ligand that went to products by itself, as for Er(tBu2amd)3) or lies lower; if not, the lowest
              saddle of the H transfer of all searches counts (corrected on 2026-12-31: CpMe of four compounds of TEST and AFTER_OH was
              1 to 4 kcal/mol too low; none of the 18 compounds of the extension changes)
PASSED with 6 of the 8 pairs, just: Er(NMe2CHCOtBu)3 lies 3.3 below Er(tBu2amd)3 (limit 3), Er(DPDMG)3 2.6 and Er(CpMe)3 0.3. By the old rule for
Fe(tBu2amd)2 it is 5. Search and thermal term were changed after the first Er result (LOG.md 2026-12-30)
One-sided limit, chosen after the 18 compounds had been calculated (working ones at most 26.8, failed ones at least 32.0 kcal/mol except
Er(tBu2amd)3): Delta G‡ above LIMIT = 30 means "does not react with water"; below it nothing is said. Test on compounds without a calculated
barrier, fixed before any of them was looked up or calculated (2026-12-30):
  set         database/external/water_limit_test.json: the compounds of water_reactivity.json without a barrier, and new ones found by the rules
              of run_water_reactivity.py (no partner needed), at most 60 atoms, first of all with metal-carbon or Cp bonds, because a wrong
              verdict is most likely there. 11 working and 9 failed ones, 3 of them beta-diketonates; InCp is calculated but not judged
  search      neb; path only if neb gives no valid saddle; whole if neb dropped starts. A compound without a saddle is not rejected
  T           middle of the reported range; for a failed one without a temperature the middle for a working compound of the metal, else 200 degC
  4  at most one in ten of the working compounds (one if there are fewer than ten) lies above LIMIT, SevenNet + D3
  5  at least half of the failed compounds without a beta-diketonate ligand lie above LIMIT
  6  fewer working compounds are rejected than by the rule "a compound with a Cp ligand does not react"
FAILED: 3 of 11 working compounds rejected (ZrCp2Me2, HfCp2Me2, Hf(CpMe)2Me2, all at 350 degC), 1 of 6 failed ones found; criterion 6 met.
The limit is not used. One limit for all temperatures is the wrong quantity: 34 kcal/mol is half a minute at 350 degC and 170 years at 100 degC
Is the barrier of a Cp ligand right if it is calculated on the intact compound? With water the Me, OMe or OiPr ligands leave first, so Cp leaves
from a metal that carries OH. Asked by the user after the test of LIMIT had failed; fixed before any of these barriers was calculated (2026-12-31):
  set         AFTER_OH: the five compounds with Cp and other ligands, the others replaced by OH; for Zr and Hf also the last Cp, M(Cp)(OH)3.
              Same search and thermal term (neb, path, whole), at the temperature of the intact compound and at T_AFTER; OH itself is not a ligand to
              remove. whole also for a compound without a saddle by neb and path. HfCp(OH)3 had none by any of them; its saddle was found
              from that of ZrCp(OH)3 with the metal exchanged (mode swap, after criteria 7 and 8 had failed on the others)
  7  Delta G‡ of Cp with OH beside it is within MARGIN of that on the intact compound for all five. If not, the intact compound is the
     wrong model for the Cp step
  8  at T_AFTER the hardest Cp step of each growing compound (Zr, Hf) lies at least MARGIN below that of each failed one (Ti)
BOTH FAILED. 7: with OH beside it the barrier is 4.2 (Zr) and 3.4 (Hf) lower, for Ti 0.9 to 2.3 higher, so the Cp step has to be calculated on
the OH compound. 8: the order is right, but ZrCp2Me2 (34.9) lies only 2.4 below Ti(CpMe5)(OMe)3 (37.3); MACE-OMol and ORB meet it by 4.7 to 14
To compare with: "a compound with a Cp ligand does not react" is right in 5 of the 8, wrong in 1 and cannot decide 2 (6 with half a
point each). Only the Er pairs can show that the barrier knows more than that, and 4 failed compounds are less than 8 independent tests.

    python scripts/benchmark/run_water_barriers.py --mode ts                                 # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode neb --metal Ti                     # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode path --metal Ti                    # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode whole --metal Er --workers 1       # main env, GPU
    python scripts/benchmark/run_water_barriers.py --mode relax                              # main env, GPU: conformers of the test compounds;
                                                                                             # then neb, path, whole with --test
    python scripts/benchmark/run_water_barriers.py --mode irc                                # main env, GPU, 2 workers
    python scripts/benchmark/run_water_barriers.py --mode swap                               # main env, GPU: HfCp(OH)3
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
CKPT = {m: mlip.data_path(f"_water_barriers_{m}_ckpt.jsonl") for m in ("ts", "neb", "path", "whole", "irc", "min", "energies", "dft")}
PAIRS = [("SnEt4", "Sn(NMe2)4", 175.0), ("BiPh3", "Bi(OCMe2iPr)3", 150.0), ("Bi(CH2SiMe3)3", "Bi(OCMe2iPr)3", 150.0)]  # no, yes, degC
CONTROL, T_CONTROL = "InMe3", 217.0
EXTENSION = [("Ti(CpMe5)(OMe)3", "Ti(OMe)4", 250.0), ("Ti(CpMe5)(OMe)3", "Ti(OiPr)4", 287.5), ("Ti(CpMe5)(OMe)3", "Ti(NMe2)4", 250.0),
             ("FeCp2", "Fe(tBu2amd)2", 125.0), ("Ni(EtCp)2", "Ni(tBu2amd)2", 100.0), ("Er(tBu2amd)3", "Er(CpMe)3", 300.0),
             ("Er(tBu2amd)3", "Er(DPDMG)3", 212.5), ("Er(tBu2amd)3", "Er(NMe2CHCOtBu)3", 200.0)]
MIN_RIGHT = 6
TRIAL = [*dict.fromkeys(n for a, b, _ in PAIRS for n in (a, b)), CONTROL]
COMPOUNDS = [*TRIAL, *dict.fromkeys(n for a, b, _ in EXTENSION for n in (a, b))]
TEST, LIMIT = {r["name"]: r for r in wh.LIMIT_TEST}, 30.0  # kcal/mol
AFTER_OH = {  # name: (metal, ligands, intact compound)
    "ZrCp2(OH)2": ("Zr", ["Cp", "Cp", "OH", "OH"], "ZrCp2Me2"), "ZrCp(OH)3": ("Zr", ["Cp", "OH", "OH", "OH"], "ZrCp2Me2"),
    "HfCp2(OH)2": ("Hf", ["Cp", "Cp", "OH", "OH"], "HfCp2Me2"), "HfCp(OH)3": ("Hf", ["Cp", "OH", "OH", "OH"], "HfCp2Me2"),
    "Hf(CpMe)2(OH)2": ("Hf", ["CpMe", "CpMe", "OH", "OH"], "Hf(CpMe)2Me2"), "Hf(CpMe)(OH)3": ("Hf", ["CpMe", "OH", "OH", "OH"], "Hf(CpMe)2Me2"),
    "Ti(CpMe)(OH)3": ("Ti", ["CpMe", "OH", "OH", "OH"], "Ti(CpMe)(OiPr)3"), "Ti(CpMe5)(OH)3": ("Ti", ["CpMe5", "OH", "OH", "OH"], "Ti(CpMe5)(OMe)3"),
}
T_AFTER = 350.0  # degC, of the growing compounds
ALL = {**wh.COMPOUNDS, **{n: (r["metal"], r["ligands"]) for n, r in TEST.items()}, **{n: (m, ligs) for n, (m, ligs, _) in AFTER_OH.items()}}
WATER = "H-OH"
N_CONF, N_SITES, MARGIN = 3, 3, 3.0
N_NEB, N_IMAGES, NEB_FMAX, NEB_STEPS = 4, 7, 0.3, 120
PATH_FMAX, PATH_STEPS = 0.1, 300
OUTSIDE, N_WHOLE = 4.0, 9  # A; images
BOUND, FREE = 1.25, 1.45  # A: O-H or X-H below BOUND is a bond, above FREE it is not
P_WATER_BAR = 1.33e-3  # 1 Torr
PBE = "PBE-D3"


def _radius(sym):
    from ase.data import atomic_numbers, covalent_radii

    return covalent_radii[atomic_numbers[sym]]


def ligands_of(name, smiles):
    """{atom bound to the metal: ligand of the compound that it belongs to}, by the whole ligand: Cp and Me both bind by C."""
    from rdkit import Chem

    def parts(smi):
        mol = Chem.RWMol(Chem.MolFromSmiles(smi))
        c, bound = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == metal), bound_atoms(smi, metal)
        for x in bound:
            mol.RemoveBond(c, x)
        return {x: Chem.MolFragmentToSmiles(mol, f) for f in Chem.GetMolFrags(mol) for x in f if x in bound}

    metal, ligands = ALL[name]
    names = {p: lig for lig in set(ligands) for p in parts(wh.complex_smiles(metal, [q for q in ligands if q == lig])).values()}
    return {x: names[p] for x, p in parts(smiles).items()}


def kind(rec):
    """Ligand that takes up H; the records of the trial do not name it, there each compound has one kind."""
    return rec.get("ligand", ALL[rec["name"]][1][0])


def bound_atoms(smiles, metal):
    """Atoms bound to the metal in the SMILES (same order as in the structures)."""
    from rdkit import Chem

    return sorted(a.GetIdx() for m in Chem.MolFromSmiles(smiles).GetAtoms() if m.GetSymbol() == metal for a in m.GetNeighbors())


def water_starts(syms, pos, metal, bound, n_sites=N_SITES):
    """[(symbols, positions, O, H, X, held pairs)]: water beside each atom X of bound (O-M-X 70 degrees), H between O and X."""
    pos, n = np.asarray(pos, dtype=float), len(syms)
    c = syms.index(metal)
    out = []
    for x in bound:
        v = pos[x] - pos[c]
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


def _init_worker(workers):
    wh.WORKERS = workers
    wh._init_worker()
    rl._CALC = wh._CALC  # the functions of run_concerted_barriers.py use this one


def _ts_one(name, conf, rec):
    import torch

    torch.cuda.empty_cache()
    found = cb._search(water_starts(rec["syms"], rec["pos"], ALL[name][0], bound_atoms(rec["smiles"], ALL[name][0])))
    return [{"name": name, "conf": conf, "path": "water", "step": 1, **o} for o in found]


def side(x, o, h, acc, c, r_mo):
    """"water" if H is on O only, "product" if it is on X only and O on the metal, else None."""
    oh, xh, mo = (float(np.linalg.norm(x[i] - x[j])) for i, j in ((o, h), (acc, h), (c, o)))
    if oh < BOUND and xh > FREE:
        return "water"
    return "product" if xh < BOUND and oh > FREE and mo < 1.3 * r_mo else None


def _held(name, rec, lig):
    """[(energy, held positions, symbols, O, H, X, start positions)] of one conformer with H going to lig, lowest first."""
    held, metal = [], ALL[name][0]
    bound = [x for x, found in sorted(ligands_of(name, rec["smiles"]).items()) if found == lig]
    for syms, pos, o, h, x, pairs in water_starts(rec["syms"], rec["pos"], metal, bound):
        e, p = cb.hold(syms, pos, pairs)
        if all(abs(e - q[0]) > 0.01 for q in held):
            held.append((e, p, syms, o, h, x, pos))
    return sorted(held, key=lambda q: q[0])


def _whole_water(syms, pos, o, h):
    """Start positions with H back at 0.97 A from O."""
    out = np.array(pos)
    out[h] = pos[o] + 0.97 * (pos[h] - pos[o]) / np.linalg.norm(pos[h] - pos[o])
    return out


def _band(syms, a, b, n):
    """NEB object and its images between two sets of positions, energies of SevenNet without D3 (the batched NEB takes one model)."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.mep import NEB, idpp_interpolate

    from run_sevenn_decomp_neb_benchmark import _fit_positions, batch_eval, make_batched_neb

    plain = rl._CALC.mixer.calcs[0]
    a, b = cb._atoms(syms, a), cb._atoms(syms, b)
    b.set_positions(_fit_positions(b, a))
    images = [a] + [a.copy() for _ in range(n)] + [b]
    for im, en, f in zip((a, b), *batch_eval(plain, syms, [a.get_positions(), b.get_positions()])):
        im.calc = SinglePointCalculator(im, energy=en, forces=f)
    start = NEB(images, method="improvedtangent")
    start.interpolate()
    idpp_interpolate(start, traj=None, log=None, fmax=0.1, steps=150)
    return images, make_batched_neb(images, plain, 0.1, 1.0)


def _rough_bands(name, conf, rec, lig):
    """Rough NEB for the N_NEB lowest held structures of one conformer with H going to lig: (record, ends, images, neb) of each;
    images and neb are None if the ends are not water and products."""
    import torch

    from run_sevenn_decomp_neb_benchmark import optimize_batched_neb

    metal, n_bands = ALL[name][0], 0
    for e, p, syms, o, h, x, pos in _held(name, rec, lig):
        if n_bands == N_NEB:
            break
        torch.cuda.empty_cache()
        c, base = syms.index(metal), {"name": name, "conf": conf, "ligand": lig, "path": "water", "step": 1, "e_held_ev": e, "donor": o, "h": h, "acceptor": x}
        r_mo = _radius(metal) + _radius("O")
        ends = [wh._relax(syms, _whole_water(syms, pos, o, h)), wh._relax(syms, cb.hold(syms, p, [(x, h, 1.08), (o, h, 2.0), (c, o, r_mo)], steps=60)[1])]
        kinds = [None if q is None else side(np.array(q["pos"]), o, h, x, c, r_mo) for q in ends]
        if kinds != ["water", "product"]:
            yield {**base, "ok": False, "why": f"ends {kinds}"}, ends, None, None
            continue
        n_bands += 1
        images, neb = _band(syms, ends[0]["pos"], ends[1]["pos"], N_IMAGES)
        info = optimize_batched_neb(neb, NEB_FMAX, NEB_STEPS)
        yield {**base, "neb": info}, ends, images, neb


def _swap_one(name, rec):
    """Sella from the saddle of the same compound of another metal."""
    syms = [ALL[name][0] if s == ALL[rec["name"]][0] else s for s in rec["syms"]]
    ts = cb.saddle(syms, np.array(rec["pos"]), rec["donor"], rec["h"], rec["acceptor"])
    return [{"name": name, **{k: rec[k] for k in ("conf", "ligand", "path", "step", "donor", "h", "acceptor")}, "start": rec["name"],
             "ok": ts is not None, **(ts or {"why": "no saddle"})}]


def _band_energies(images, neb):
    """Energies (eV) of the images with D3 and the fields of the record that describe the band."""
    neb.get_forces()
    band = [cb._atoms(im.get_chemical_symbols(), im.get_positions()).get_potential_energy() for im in images]
    return band, {"band_kcal": [round((v - band[0]) * rl.EV_TO_KCAL, 1) for v in band]}


def _neb_one(name, conf, rec, lig):
    """Sella from the highest image of each rough band, and from the midpoints beside it if that fails."""
    import time

    out = []
    for base, ends, images, neb in _rough_bands(name, conf, rec, lig):
        if images is None:
            out.append(base)
            continue
        band, fields = _band_energies(images, neb)
        base.update(fields)
        syms, o, h, x, top = ends[0]["syms"], base["donor"], base["h"], base["acceptor"], int(np.argmax(band))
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
            if ts is not None:
                break
    return out


def _path_one(name, conf, rec, lig):
    """The bands of _neb_one down to PATH_FMAX, then Sella from the highest image along the band."""
    from run_sevenn_decomp_neb_benchmark import optimize_batched_neb

    out = []
    for base, ends, images, neb in _rough_bands(name, conf, rec, lig):
        if images is None:
            continue  # recorded by _neb_one
        base["neb"] = optimize_batched_neb(neb, PATH_FMAX, PATH_STEPS)
        band, fields = _band_energies(images, neb)
        syms, q, top = ends[0]["syms"], [im.get_positions() for im in images], int(np.argmax(band))
        base.update(fields, start="path", band_top_ev=band[top], syms=syms, band_top_pos=q[top].round(5).tolist())
        if top in (0, len(band) - 1):
            out.append({**base, "ok": False, "why": "no maximum inside the band"})
            continue
        o, h, x, c = base["donor"], base["h"], base["acceptor"], syms.index(ALL[name][0])
        base["top_o_h_x_h_m_o"] = distances(q[top], o, h, x, c)
        ts = cb.saddle(syms, q[top], o, h, x, q[top + 1] - q[top - 1])
        if ts is None:
            out.append({**base, "ok": False, "why": "no saddle"})
            continue
        out.append({**base, "ok": True, **ts, "on_band": on_band(ts["e_ev"], band[top], distances(ts["pos"], o, h, x, c), base["top_o_h_x_h_m_o"])})
    return out


def _outside(syms, pos, o, h, c):
    """Relaxed structure with the water molecule outside the ligands, moved away from the metal in steps, or None."""
    away = (pos[o] - pos[c]) / np.linalg.norm(pos[o] - pos[c])
    for d in (1.0, 2.0, 3.0, 4.0):
        q = _whole_water(syms, pos, o, h)
        q[-3:] += d * away
        r = wh._relax(syms, q)
        if r is not None and distances(r["pos"], o, h, o, c)[2] > OUTSIDE:
            return r
    return None


def _products(syms, p, o, h, x, c, r_mo):
    """Relaxed products from a held structure, with X pulled off the metal if H goes back to O, or None."""
    d = np.linalg.norm(p[x] - p[c])
    for pairs, steps in (([(x, h, 1.08), (o, h, 2.0), (c, o, r_mo)], 60), ([(x, h, 1.0), (o, h, 2.5), (c, o, r_mo), (c, x, d + 1.0)], 150),
                         ([(x, h, 1.0), (o, h, 3.0), (c, o, r_mo), (c, x, d + 2.0)], 150)):
        r = wh._relax(syms, cb.hold(syms, p, pairs, steps=steps)[1])
        if r is not None and side(np.array(r["pos"]), o, h, x, c, r_mo) == "product":
            return r
    return None


def maxima(band):
    """Indices of the inner maxima of a band, highest first."""
    return sorted((i for i in range(1, len(band) - 1) if band[i] > band[i - 1] and band[i] >= band[i + 1]), key=lambda i: -band[i])


def top_saddle(band, search):
    """Highest saddle of a band; search(i) starts at image i. None if a maximum that may lie above the saddles found gives none."""
    found = []
    for i in maxima(band):
        if found and band[i] < max(f["e_ev"] for f in found):
            break  # the images lie above the saddles, so the rest of the band is lower
        ts = search(i)
        if ts is None or not ts["gate"]:
            return None
        found.append(ts)
    return max(found, key=lambda f: f["e_ev"]) if found else None


def gate(ends, d_mo, r_mo):
    """The two relaxed sides (O-H, X-H, M-O) of a saddle with M-O d_mo: O further out on one; further in, or H transferred, on the other."""
    out, near = sorted(ends, key=lambda d: -d[2])
    return bool(out[0] < BOUND and out[2] > d_mo and (near[2] < d_mo or (near[1] < BOUND and near[2] < 1.3 * r_mo)))


def _gate_saddle(syms, pos, tangent, o, h, x, c):
    """Sella along the band; one imaginary mode of any size (ones below 20 cm-1 are noise of the finite differences) and the relaxed
    structures on both sides of it."""
    from ase.data import atomic_masses, atomic_numbers
    from sella import Sella

    from run_neutral_ligand_loss import frequencies, hessian

    at = cb._atoms(syms, pos)
    opt = Sella(at, order=1, internal=False, logfile=None)
    opt.pes.v0 = (tangent / np.linalg.norm(tangent)).ravel() @ opt.pes.get_Ufree()
    if not opt.run(fmax=0.02, steps=600):
        return None
    q, e, hess = at.get_positions(), float(at.get_potential_energy()), hessian(at)
    freqs = frequencies(hess, syms, q)
    if freqs[0] > -20.0:
        return None
    m = np.repeat([atomic_masses[atomic_numbers[s]] for s in syms], 3)
    v = (np.linalg.eigh(hess / np.sqrt(np.outer(m, m)))[1][:, 0] / np.sqrt(m)).reshape(-1, 3)
    v *= 0.25 / np.linalg.norm(v, axis=1).max()
    ends = [wh._relax(syms, q + s * v) for s in (1, -1)]
    if None in ends:
        return None
    d = distances(q, o, h, x, c)
    return {"syms": syms, "pos": np.round(q, 4).tolist(), "e_ev": e, "freqs_cm": freqs.round(2).tolist(), "d_donor_h": d[0], "d_acceptor_h": d[1],
            "ends": [distances(r["pos"], o, h, x, c) for r in ends], "ends_e_ev": [r["e_ev"] for r in ends],
            "gate": gate([distances(r["pos"], o, h, x, c) for r in ends], d[2], _radius(syms[c]) + _radius("O"))}


def _whole_one(name, conf, rec, lig):
    """Bands from water outside the ligands to the products; the highest saddle of each is its barrier."""
    import torch

    from run_sevenn_decomp_neb_benchmark import optimize_batched_neb

    out, metal, n_bands = [], ALL[name][0], 0
    for e, p, syms, o, h, x, pos in _held(name, rec, lig):
        if n_bands == N_NEB:
            break
        torch.cuda.empty_cache()
        c = syms.index(metal)
        base = {"name": name, "conf": conf, "ligand": lig, "path": "water", "step": 1, "e_held_ev": e, "donor": o, "h": h, "acceptor": x, "start": "whole"}
        ends = [_outside(syms, pos, o, h, c), _products(syms, p, o, h, x, c, _radius(metal) + _radius("O"))]
        if None in ends:
            out.append({**base, "ok": False, "why": f"no {'water' if ends[0] is None else 'product'} end"})
            continue
        n_bands += 1
        images, neb = _band(syms, ends[0]["pos"], ends[1]["pos"], N_WHOLE)
        info = [optimize_batched_neb(neb, PATH_FMAX, PATH_STEPS)]
        neb.climb = True
        info.append(optimize_batched_neb(neb, 0.05, 200, plateau=(50, 0.1, 0.10)))
        band, fields = _band_energies(images, neb)
        q = [im.get_positions() for im in images]
        base.update(fields, neb=info, band_o_h_x_h_m_o=[distances(k, o, h, x, c) for k in q])
        best = top_saddle(band, lambda i: _gate_saddle(syms, q[i], q[i + 1] - q[i - 1], o, h, x, c))
        out.append({**base, "ok": best is not None, **(best or {"why": "no saddle" if maxima(band) else "no maximum inside the band"})})
    return out


def distances(pos, o, h, x, c):
    """O-H, X-H and M-O (A)."""
    pos = np.asarray(pos)
    return [round(float(np.linalg.norm(pos[i] - pos[j])), 3) for i, j in ((o, h), (x, h), (c, o))]


def on_band(e, e_top, d, d_top):
    """The saddle is the highest point of the band: energies (eV) within 1 kcal/mol and the three distances within 0.3 A."""
    return bool(abs(e - e_top) * rl.EV_TO_KCAL <= 1.0 and np.abs(np.subtract(d, d_top)).max() <= 0.3)


def _irc_one(rec):
    out = cb._irc_one(rec)[0]
    return [{**out, "conf": rec["conf"]}]


def _freq_one(name, rec):
    return [{"name": name, **{k: rec[k] for k in ("syms", "pos", "e_ev")},
             "freqs_cm": cb._freqs(cb._atoms(rec["syms"], rec["pos"])).round(2).tolist()}]


def _pool(mode, fn, jobs, workers=wh.WORKERS):
    if not jobs:
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(workers,)) as pool, open(CKPT[mode], "a", encoding="utf-8") as fh:
        futs = {pool.submit(fn, *j): j[0] for j in jobs}
        for k, fut in enumerate(as_completed(futs), start=1):
            fh.write("".join(json.dumps(o) + "\n" for o in fut.result()))  # all records of a job or none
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
    _pool("ts", _ts_one, [(n, k, r) for n in TRIAL for k, r in enumerate(conformers(n)) if (n, k) not in done])


def run_relax():
    """Conformers of the compounds of TEST and AFTER_OH, in the checkpoint of run_water_hydrolysis.py."""
    done = {(r["key"], r["seed"]) for r in wh._read("relax")}
    wh._pool("relax", wh._relax_one, [(n, wh.complex_smiles(*ALL[n]), seed) for n in (*TEST, *AFTER_OH)
                                      for seed in (*wh.SEEDS, *wh.SEEDS_PLAIN) if (n, seed) not in done])


def dropped():
    """Compounds of which neb dropped starts, because an end was not water or products."""
    return list(dict.fromkeys(r["name"] for r in cb._read(CKPT["neb"]) if r.get("why", "").startswith("ends")))


def run_bands(mode, metal, workers, test=False):
    """Mode neb, path or whole; of the compounds of TEST and AFTER_OH or of the others. Smallest molecules first."""
    tested = [*TEST, *AFTER_OH]
    done, found = {(r["name"], r["conf"], kind(r)) for r in cb._read(CKPT[mode])}, {n for n, _ in saddles()}
    names = {"neb": lambda: [*COMPOUNDS, *tested], "whole": lambda: [*dropped(), *(n for n in AFTER_OH if n not in found)], "path": lambda: [*COMPOUNDS[len(TRIAL):], *(n for n in tested if n not in found)]}[mode]()
    names = sorted((n for n in names if metal in (None, ALL[n][0]) and (n in tested) == test), key=lambda n: len(conformers(n)[0]["syms"]))
    _pool(mode, {"neb": _neb_one, "path": _path_one, "whole": _whole_one}[mode],
          [(n, k, r, lig) for n in names for k, r in enumerate(conformers(n)) for lig in dict.fromkeys(ALL[n][1]) if lig != "OH" and (n, k, lig) not in done], workers)


def run_swap():
    found = saddles()
    _pool("neb", _swap_one, [(n, found[k, ligs[0]]) for n, (_, ligs, _) in AFTER_OH.items() if (n, ligs[0]) not in found
                             for k, (_, same, _) in AFTER_OH.items() if same == ligs and (k, ligs[0]) in found], 1)


def same_compound(rec, mono):
    """The bonds inside the ligands are those of the relaxed structure, and every ligand but the one of X is still on the metal."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from dimer_search_v2 import _bonds

    n, c = len(mono["syms"]), mono["syms"].index(ALL[rec["name"]][0])
    before, now = ({(i, j) for i, j, _ in _bonds(q["syms"][:n], np.array(q["pos"])[:n])} for q in (mono, rec))
    inside = sorted(p for p in before if c not in p)
    ligand = connected_components(coo_matrix((np.ones(len(inside)), np.transpose(inside)), shape=(n, n)), directed=False)[1]  # one label per atom
    held = {ligand[i] for p in now if c in p for i in p} | {ligand[rec["acceptor"]], ligand[c]}
    return set(inside) == {p for p in now if c not in p} and held == set(ligand)


def connects(irc):
    """The two ends are water and products (distances O-H and X-H of each end)."""
    d = sorted(irc["ends_donor_h_acceptor_h"])
    return d[0][0] < BOUND and d[0][1] > FREE and d[1][0] > FREE and d[1][1] < BOUND


def valid(rec, irc):
    """The IRC joins water and products, or it starts at water and the saddle is the highest point of a band that does."""
    return connects(irc) or bool(rec.get("on_band") and any(oh < BOUND and xh > FREE for oh, xh in irc["ends_donor_h_acceptor_h"]))


def searched():
    return [r for mode in ("ts", "neb", "path", "whole") for r in cb._read(CKPT[mode])]


def transfers(rec):
    """The saddle moves H from O to X: H is nearer to O at one end and nearer to X at the other."""
    return len({oh < xh for oh, xh, _ in rec["ends"]}) == 2


def saddles():
    """{(name, ligand): lowest saddle of all searches}, without those of another molecule or that are not valid by their IRC. Where a
    whole path is known, only whole paths count, unless its saddle is only the way in of water and the H transfer is not downhill: then the
    higher one of it and the lowest saddle of the H transfer."""
    mono, irc = wh.lowest("relax"), {(r["name"], r["e_ev"]): r for r in cb._read(CKPT["irc"])}
    recs = [r for r in searched() if r["ok"] and same_compound(r, mono[r["name"]])
            and (r.get("start") == "whole" or (r["name"], r["e_ev"]) not in irc or valid(r, irc[r["name"], r["e_ev"]]))]
    whole = {(r["name"], kind(r)) for r in recs if r.get("start") == "whole"}
    low = cb.lowest([r for r in recs if r.get("start") == "whole" or (r["name"], kind(r)) not in whole], lambda r: (r["name"], kind(r)))
    downhill = {(r["name"], kind(r)) for r in searched() if r.get("why") == "ends ['product', 'product']"}
    way_in = {k for k in whole - downhill if not transfers(low[k])}
    h = cb.lowest([r for r in recs if r.get("start") != "whole" or transfers(r)], lambda r: (r["name"], kind(r)))
    return {k: max(r, h[k], key=lambda q: q["e_ev"]) if k in way_in else r for k, r in low.items() if k not in way_in or k in h}


def limits():
    """{(name, ligand): highest image of the lowest converged band} for the compounds of EXTENSION without a valid saddle: an upper limit
    of the barrier."""
    mono, found = wh.lowest("relax"), saddles()
    recs = [{**{k: r[k] for k in ("name", "ligand", "acceptor", "syms")}, "pos": r["band_top_pos"], "e_ev": r["band_top_ev"], "ok": True}
            for r in cb._read(CKPT["path"]) if "band_top_pos" in r and r["neb"]["stop"] == "fmax" and (r["name"], kind(r)) not in found]
    return cb.lowest([r for r in recs if same_compound(r, mono[r["name"]])], lambda r: (r["name"], kind(r)))


def run_irc():
    while True:
        done = {(r["name"], r["e_ev"]) for r in cb._read(CKPT["irc"])}
        todo = [(r,) for r in saddles().values() if r.get("start") != "whole" and (r["name"], r["e_ev"]) not in done]
        if not todo:
            break
        _pool("irc", _irc_one, todo)
    done, low = {r["name"] for r in cb._read(CKPT["min"])}, wh.lowest("relax")
    _pool("min", _freq_one, [(n, low[n]) for n in (*dict.fromkeys(n for n, _ in (*saddles(), *limits())), WATER) if n not in done])


def run_energies():
    from ase import Atoms

    recs = [("min", r) for r in cb._read(CKPT["min"])] + [("ts", r) for r in saddles().values()] + [("limit", r) for r in limits().values()]
    out = [{"kind": k, "name": r["name"], "e_ev": r["e_ev"]} for k, r in recs]
    for model in rl.OMOL_MODELS:
        calc = mlip.OmolSinglePoint(model)
        for (_, r), o in zip(recs, out):
            e = {}
            for spin in next((s for m, s in wh.SPINS.items() if m in r["syms"]), (1,)):
                at = Atoms(r["syms"], positions=r["pos"])
                at.info.update(charge=0, spin=spin)
                for c in calc._calcs.values():
                    c.reset()  # ASE returns the cached energy if only the spin changes
                e[spin] = float(calc.get_potential_energy(at))
            o[model], o[f"{model} spin"] = min(e.values()), min(e, key=e.get)
    with open(CKPT["energies"], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(o) + "\n" for o in out)


def run_dft():
    """PBE-D3(BJ)/def2-TZVP on the reactants, water and the lowest saddles; smallest structures first. Closed shells only."""
    import run_concerted_barriers_dft as cd

    cd.ECP |= {"In", "Sn", "Bi"}
    cd.FUNCTIONALS[PBE] = ("pbe", "d3bj")
    done = {(r["kind"], r["name"], r["e_ev"]) for r in cb._read(CKPT["dft"])}
    recs = [("min", r) for r in cb._read(CKPT["min"])] + [("ts", r) for r in saddles().values()]
    for kind, r in sorted(recs, key=lambda q: len(q[1]["syms"])):
        if (kind, r["name"], r["e_ev"]) in done or set(wh.SPINS) & set(r["syms"]):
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


def right(dg):
    """{pair of EXTENSION: right in the judged model, for Fe and Ni in the check models too} from Delta G‡ by model and (name, degC)."""
    return {f"{b} / {a}": all((a, t) in dg[m] and (b, t) in dg[m] and dg[m][b, t] <= dg[m][a, t] - MARGIN
                              for m in (wh.JUDGED, *(rl.OMOL_MODELS if ALL[a][0] in ("Fe", "Ni") else ()))) for a, b, t in EXTENSION}


def limit_test(dg):
    """Test of LIMIT from Delta G‡ by name: rejected compounds and criteria 4 to 6."""
    judged = [r for r in TEST.values() if r["judged"]]
    yes = [r for r in judged if r["outcome"] == "yes"]
    no = [r for r in judged if r["outcome"] == "no" and not r["beta_diketonate"]]
    rejected = [r["name"] for r in TEST.values() if dg.get(r["name"], 0.0) > LIMIT]
    wrong, cp = [r["name"] for r in yes if r["name"] in rejected], [r["name"] for r in yes if any(q.startswith("Cp") for q in r["ligands"])]
    return {"rejected": rejected, "no_saddle": [n for n in TEST if n not in dg], "wrongly_rejected": wrong, "wrongly_rejected_by_cp_rule": cp,
            "found": [r["name"] for r in no if r["name"] in rejected], "to_find": [r["name"] for r in no],
            "criteria_met": {"4": len(wrong) <= max(1, len(yes) // 10), "5": 2 * sum(r["name"] in rejected for r in no) >= len(no), "6": len(wrong) < len(cp)}}


def after_oh(dg):
    """Cp steps with OH beside it against the intact compound and criteria 7 and 8, from Delta G‡ by (name, ligand, degC); {} until all are there."""
    rows = {}
    for n, (_, ligs, intact) in AFTER_OH.items():
        t, first = temperature(intact), ligs.count(ligs[0]) == ALL[intact][1].count(ligs[0])
        if any(k not in dg for k in ((n, ligs[0], t), (n, ligs[0], T_AFTER), (intact, ligs[0], t))):
            return {}
        rows[n] = {"intact": intact, "ligand": ligs[0], "t_c": t, "dg_intact": dg[intact, ligs[0], t], "dg_after_oh": dg[n, ligs[0], t], "first_cp": first}
    hardest = {i: max(dg[n, ligs[0], T_AFTER] for n, (_, ligs, j) in AFTER_OH.items() if j == i) for _, _, i in AFTER_OH.values()}
    yes, no = [i for i in hardest if TEST.get(i, {}).get("outcome") == "yes"], [i for i in hardest if TEST.get(i, {}).get("outcome") != "yes"]
    return {"rows": rows, f"hardest_{T_AFTER:g}C": hardest,
            "criteria_met": {"7": all(abs(r["dg_after_oh"] - r["dg_intact"]) <= MARGIN for r in rows.values() if r["first_cp"]),
                             "8": all(hardest[y] <= hardest[f] - MARGIN for y in yes for f in no)}}


def temperature(name):
    """degC at which a compound of AFTER_OH is compared with its intact one."""
    return TEST[name]["t_calc_c"] if name in TEST else next(t for a, _, t in EXTENSION if a == name)


def run_aggregate():
    from run_neutral_ligand_loss import quasi_rrho_terms, thermal_terms

    mins, ts = {r["name"]: r for r in cb._read(CKPT["min"])}, searched()
    irc = {(r["name"], r["e_ev"]): r for r in cb._read(CKPT["irc"])}
    single = {(r["name"], r["e_ev"]): r for r in cb._read(CKPT["energies"])}  # of the check models, by structure
    for r in cb._read(CKPT["dft"]):
        if r["converged"] and (r["name"], r["e_ev"]) in single:
            single[r["name"], r["e_ev"]][PBE] = r[PBE]
    models = [wh.JUDGED, *rl.OMOL_MODELS, PBE]

    def energies(rec):
        """{model: energy (eV) of this structure}"""
        return {wh.JUDGED: rec["e_ev"], **{m: v for m, v in single.get((rec["name"], rec["e_ev"]), {}).items() if m in models}}

    def delta_e(rec):
        e = [energies(r) for r in (rec, mins[rec["name"]], mins[WATER])]
        return {m: (e[0][m] - e[1][m] - e[2][m]) * rl.EV_TO_KCAL for m in models if all(m in q for q in e)}

    def thermal(rec, t, raised=False):
        """Delta G‡ - Delta E‡ of a saddle; raised: modes below 100 cm-1 raised instead of quasi-RRHO"""
        h, entropy = cb.saddle_terms(rec, t) if raised else quasi_rrho_terms({"symbols": rec["syms"], "pos": rec["pos"]}, np.array(rec["freqs_cm"]), t, saddle=True)
        for m in (rec["name"], WATER):
            h0, s0 = (thermal_terms if raised else quasi_rrho_terms)({"symbols": mins[m]["syms"], "pos": mins[m]["pos"]}, np.array(mins[m]["freqs_cm"]), t)
            h, entropy = h - h0, entropy - s0
        return h - t * entropy

    dg, out, finished, by_ligand = {m: {} for m in models}, [], [], {m: {} for m in models}
    for (name, lig), s in sorted(saddles().items(), key=lambda q: list(ALL).index(q[0][0])):
        ends = s["ends"] if "ends" in s else irc.get((name, s["e_ev"]), {}).get("ends_donor_h_acceptor_h")
        if ends is None or name not in mins:
            continue  # not finished
        found = [r for r in ts if r["name"] == name and kind(r) == lig]
        finished.append(s)
        x, n, de = np.array(s["pos"]), len(mins[name]["syms"]), delta_e(s)
        intact = AFTER_OH[name][2] if name in AFTER_OH else name
        rec = {"name": name, "ligand": lig, "grows": intact in {b for _, b, _ in PAIRS + EXTENSION} | {CONTROL} or TEST.get(intact, {}).get("outcome") == "yes", "saddles": sum(r["ok"] for r in found),
               "searches": len(found), "search": s.get("start", "direct"), "imag_cm1": min(s["freqs_cm"]), "acceptor": s["syms"][s["acceptor"]], "d_o_h": s["d_donor_h"],
               "d_x_h": s["d_acceptor_h"], "d_m_o": round(float(np.linalg.norm(x[n] - x[s["syms"].index(ALL[name][0])])), 3),
               "irc_ends_o_h_x_h": [d[:2] for d in ends], "delta_e": {m: round(v, 1) for m, v in de.items()}}
        out.append(rec)
        for t_c in sorted({t for a, b, t in PAIRS + EXTENSION if name in (a, b)} | ({T_CONTROL} if name in TRIAL else set()) | ({TEST[name]["t_calc_c"]} if name in TEST else set())
                          | ({temperature(AFTER_OH[name][2]), T_AFTER} if name in AFTER_OH else set())):
            t = t_c + 273.15
            here = {m: float(v + thermal(s, t)) for m, v in de.items()}
            for m, v in here.items():
                dg[m][name, t_c] = max(v, dg[m].get((name, t_c), v))  # all kinds of ligands have to leave
                by_ligand[m][name, lig, t_c] = v
            rec[f"delta_g_{t_c:g}C"] = {m: round(v, 1) for m, v in here.items()}
            rec[f"delta_g_{t_c:g}C_raised"] = round(float(de[wh.JUDGED] + thermal(s, t, raised=True)), 1)
            rec[f"half_life_s_{t_c:g}C"] = float(f"{half_life_s(here[wh.JUDGED], t):.1e}")
    by_saddle = right(dg)  # the rule before the change
    for (name, lig), s in limits().items():
        if name not in mins:
            continue  # not finished
        rec = {"name": name, "ligand": lig, "grows": name in {b for _, b, _ in EXTENSION}, "upper_limit": True, "delta_e": {m: round(v, 1) for m, v in delta_e(s).items()}}
        out.append(rec)
        for t_c in sorted({t for a, b, t in EXTENSION if name in (a, b)}):
            here = {m: float(v + max(thermal(q, t_c + 273.15) for q in finished if q["name"] in COMPOUNDS)) for m, v in delta_e(s).items()}
            rec[f"delta_g_{t_c:g}C"] = {m: round(v, 1) for m, v in here.items()}
            if rec["grows"]:  # an upper limit does not show that a barrier is high
                for m, v in here.items():
                    dg[m][name, t_c] = v
    for r in out:
        print(r)
    met = {m: verdict(dg[m]) for m in models if all((n, T_CONTROL) in dg[m] for n in TRIAL)}
    for m in models:
        print(m, met.get(m), {f"{b} - {a}": round(dg[m][b, t] - dg[m][a, t], 1) for a, b, t in PAIRS + EXTENSION if (a, t) in dg[m] and (b, t) in dg[m]},
              {f"{CONTROL} - {a}": round(dg[m][CONTROL, T_CONTROL] - dg[m][a, T_CONTROL], 1) for a, _, _ in PAIRS if (a, T_CONTROL) in dg[m]})
    pairs_right, kinds = right(dg), {(r["name"], kind(r)) for r in ts}
    print(sum(by_saddle.values()), by_saddle, sum(pairs_right.values()), pairs_right, sep="\n")
    if all((n, lig) in kinds for n in COMPOUNDS for lig in ALL[n][1]):
        met[wh.JUDGED]["3"] = sum(pairs_right.values()) >= MIN_RIGHT
        print(met[wh.JUDGED])
    test, judged = {}, wh.JUDGED
    if all((n, lig) in kinds for n in TEST for lig in ALL[n][1]):  # nothing is said before all are calculated
        test = {m: limit_test({n: dg[m][n, r["t_calc_c"]] for n, r in TEST.items() if (n, r["t_calc_c"]) in dg[m]}) for m in models[:3]}
        print(*test.items(), sep="\n")
        met[judged].update(test[judged]["criteria_met"])
    after = {m: after_oh(by_ligand[m]) for m in models[:3]}
    print(*after.items(), sep="\n")
    met[judged].update(after[judged].get("criteria_met", {}))
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"description": "Barrier (kcal/mol, 1 bar) of M-L + H2O -> M-OH + H-L from the separated molecules. Criteria: docstring "
                                               "of the script; judged: " + wh.JUDGED, "script": "scripts/benchmark/run_water_barriers.py"},
                   "criteria_met": met, "extension_right": pairs_right, "extension_right_saddles_only": by_saddle, "limit_test": test, "after_oh": after, "records": out}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["relax", "ts", "neb", "path", "whole", "swap", "irc", "energies", "dft", "aggregate"], required=True)
    ap.add_argument("--metal", choices=sorted({m for m, _ in ALL.values()}), help="modes neb, path and whole: only the compounds of this metal")
    ap.add_argument("--workers", type=int, choices=[1, 2], default=wh.WORKERS, help="modes neb, path and whole; 1 for about 100 atoms (GPU memory)")
    ap.add_argument("--test", action="store_true", help="modes neb, path and whole: the compounds of the test of LIMIT")
    args = ap.parse_args()
    if args.mode in ("neb", "path", "whole"):
        run_bands(args.mode, args.metal, args.workers, args.test)
    else:
        {"relax": run_relax, "ts": run_ts, "swap": run_swap, "irc": run_irc, "energies": run_energies, "dft": run_dft, "aggregate": run_aggregate}[args.mode]()
