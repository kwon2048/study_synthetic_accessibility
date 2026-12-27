"""Regression tests for the 8 correctness fixes from the dev_sw code review.

Uses an ASE Lennard-Jones calculator in place of SevenNet so the 3D pipeline runs
in seconds; only control flow and bookkeeping are checked, not physical values.
"""

from __future__ import annotations

import math
import os
import sys
import types

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(PROJECT_ROOT, "scripts", "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import element_physics  # noqa: E402
import run_ligand_redistribution  # noqa: E402
import run_phase2_sevenn_features as p2  # noqa: E402
import mlip  # noqa: E402
import tmc_sa_scorer  # noqa: E402

PB_AMIDE = "C[Si](C)(C)N([Si](C)(C)C)[Pb]N([Si](C)(C)C)[Si](C)(C)C"
FERROCENE = "[Fe](C1C=CC=C1)C1C=CC=C1"
NA_TBUO = "[Na]OC(C)(C)C"


def _lj() -> LennardJones:
    return LennardJones(sigma=1.0, epsilon=0.01, rc=4.0, smooth=True)


class _FailBelowN(LennardJones):
    """LJ calculator that raises for any system smaller than ``n_min`` atoms (fragment relaxations)."""

    def __init__(self, n_min: int):
        super().__init__(sigma=1.0, epsilon=0.01, rc=4.0, smooth=True)
        self.n_min = n_min

    def calculate(self, atoms=None, properties=None, system_changes=None):
        if atoms is not None and len(atoms) < self.n_min:
            raise RuntimeError("simulated fragment failure")
        super().calculate(atoms, properties, system_changes)


# 1. Central atom of the 3D pipeline must match the intrinsic rule (no METAL_SET whitelist)
@pytest.mark.parametrize("smi,expected", [(PB_AMIDE, "Pb"), (FERROCENE, "Fe")])
def test_phase2_center_atom_is_intrinsic(smi, expected):
    out = p2.compute_precursor_physical_features(smi, _lj(), frag_cache={}, return_coords=True)
    assert out["center_atom"] == expected
    assert out["symbols"][out["center_idx"]] == expected


# 2. Elements missing from the stored isolated-atom energies must not fall back to -1.0 eV
def test_phase2_e_coh_uses_calculator_for_missing_elements():
    calc = _lj()
    out = p2.compute_precursor_physical_features(NA_TBUO, calc, frag_cache={})
    syms = out["symbols"]
    stored = mlip.element_refs()["isolated_atom_ev"]
    assert "Na" not in stored
    na = Atoms("Na", positions=[[0.0, 0.0, 0.0]], cell=[50.0] * 3, pbc=False)
    na.calc = _lj()
    e_na = float(na.get_potential_energy())  # LJ single atom: 0.0 eV
    e_iso = sum(e_na if s == "Na" else stored[s] for s in syms)
    expected = (e_iso - out["e_eq"]) / len(syms)
    assert out["e_coh"] == pytest.approx(expected, abs=2e-3)


# 3. permodel-prep must read eta1 coordinates in RDKit order even after --mode hapto
def test_eta1_pos_prefers_stored_eta1_reference():
    eta1 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    eta5 = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    sp = {"e_sevenn_ev": -10.0, "pos": eta5, "hapticity_searched": True,
          "eta1_reference": {"e_sevenn_ev": -9.0, "pos": eta1}}
    assert run_ligand_redistribution._eta1_pos(sp) == eta1
    # never searched: stored pos is the eta1 minimum
    assert run_ligand_redistribution._eta1_pos({"e_sevenn_ev": -9.0, "pos": eta1}) == eta1
    # searched by an older run that kept eta1: energies equal, pos is still eta1
    sp_kept = {"e_sevenn_ev": -9.0, "pos": eta1, "hapticity_searched": True,
               "eta1_reference": {"e_sevenn_ev": -9.0}}
    assert run_ligand_redistribution._eta1_pos(sp_kept) == eta1
    # searched by an older run where eta5 won and eta1 coordinates were lost
    sp_lost = {"e_sevenn_ev": -10.0, "pos": eta5, "hapticity_searched": True,
               "eta1_reference": {"e_sevenn_ev": -9.0}}
    with pytest.raises(ValueError):
        run_ligand_redistribution._eta1_pos(sp_lost)


# 4. With 3 valid models a 2/3 majority must raise the consensus risk flag
def test_ensemble_three_models_majority_flags():
    res = tmc_sa_scorer.compute_ensemble_sapis_metrics(
        base_sa=2.0, vbur_val=60.0, v_min=44.0, is_coord_center=True,
        model_metrics={
            "A": {"bde_min": 12.0, "de_dimer": -30.0},
            "B": {"bde_min": 15.0, "de_dimer": -28.0},
            "C": {"bde_min": 80.0, "de_dimer": 1.0},
        },
    )
    assert "low_bde_thermal_risk" in res["phys_risk_flags"]
    assert "dimer_association_risk" in res["phys_risk_flags"]  # renamed upstream (13ea081)


def test_ensemble_two_models_still_require_both():
    res = tmc_sa_scorer.compute_ensemble_sapis_metrics(
        base_sa=2.0, vbur_val=60.0, v_min=44.0, is_coord_center=True,
        model_metrics={"A": {"bde_min": 12.0}, "B": {"bde_min": 80.0}},
    )
    assert "low_bde_thermal_risk" not in res["phys_risk_flags"]


# A dimer of a relaxed geometry cannot be strongly unbound: such a value is a model error, not evidence
def test_dimer_verdict_is_held_when_a_model_gives_a_strongly_unbound_dimer():
    metrics = {"A": {"bde_min": 12.0, "de_dimer": -30.0}, "B": {"bde_min": 15.0, "de_dimer": -28.0},
               "C": {"bde_min": 14.0, "de_dimer": 30.3}}
    kw = dict(base_sa=2.0, vbur_val=60.0, v_min=44.0, is_coord_center=True, model_metrics=metrics)
    res = tmc_sa_scorer.compute_ensemble_sapis_metrics(**kw)
    assert res["phys_risk_flags"] == ["low_bde_thermal_risk"]
    assert res["hold_reasons"] == ["dimer: C +30.3 kcal/mol"]
    # a wrong input structure voids every physics verdict
    res = tmc_sa_scorer.compute_ensemble_sapis_metrics(input_problems=["structure: Ir 12 e-"], **kw)
    assert res["phys_risk_flags"] == []
    assert res["hold_reasons"] == ["structure: Ir 12 e-", "dimer: C +30.3 kcal/mol"]
    metrics["C"]["de_dimer"] = 9.9
    assert tmc_sa_scorer.compute_ensemble_sapis_metrics(**kw)["hold_reasons"] == []


# 5. Failed ligand scoring must not return the best possible score 1.0
def test_ligand_sa_scoring_failure_falls_back_to_sa_val(monkeypatch):
    def _boom(_mol):
        raise RuntimeError("scorer failure")

    monkeypatch.setattr(tmc_sa_scorer.sascorer, "calculateScore", _boom)
    assert tmc_sa_scorer.compute_ligand_sa("CCO[Ti](OCC)(OCC)OCC", 2.5, 9.9, br_scorer=None) == 2.5


def test_ligand_sa_simple_inorganic_ligands_still_one():
    assert tmc_sa_scorer.compute_ligand_sa("Cl[Ti](Cl)(Cl)Cl", 6.0, 9.9, br_scorer=None) == 1.0


# 6. Gate and TMC-SA must use the same Track 1 SA (BR-SAScore for non-coordinating inhibitors)
def test_unified_track1_base_sa_for_inhibitor(monkeypatch):
    syba_pkg = types.ModuleType("syba")
    syba_mod = types.ModuleType("syba.syba")
    syba_mod.SybaClassifier = object
    monkeypatch.setitem(sys.modules, "syba", syba_pkg)
    monkeypatch.setitem(sys.modules, "syba.syba", syba_mod)
    if "xgboost" not in sys.modules:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "xgboost", types.ModuleType("xgboost"))
    import run_unified_latest_160_analysis as uni

    phys = {"ligand_sa": 4.6, "br_sascore": 3.2}
    assert uni._track1_base_sa(phys, 4.6, "Inhibitor", is_coord_center=False) == 3.2
    assert uni._track1_base_sa(phys, 4.6, "Inhibitor", is_coord_center=True) == 4.6
    assert uni._track1_base_sa(phys, 4.6, "Precursor", is_coord_center=False) == 4.6
    assert uni._track1_base_sa(None, 2.7, "Inhibitor", is_coord_center=False) == 2.7


# 7. Linear rotors need the linear rotational partition function
def _ref_tds_dimer(pos, syms, temperature_k, linear):
    """Independent -T*DeltaS_dimer (kcal/mol) from Sackur-Tetrode + rigid rotor (sigma = 1)."""
    kb, h, amu, r = 1.380649e-23, 6.62607015e-34, 1.6605390666e-27, 1.987204258e-3
    from ase.data import atomic_masses, atomic_numbers

    m = np.array([atomic_masses[atomic_numbers[s]] for s in syms])
    m_kg = m.sum() * amu
    q_tr = (2 * math.pi * m_kg * kb * temperature_k / h ** 2) ** 1.5 * kb * temperature_k / 1.0e5
    s_tr = r * (math.log(q_tr) + 2.5)
    ds_tr = (s_tr + 1.5 * r * math.log(2.0)) - 2 * s_tr
    rc = (pos - (pos * m[:, None]).sum(0) / m.sum()) * 1e-10
    inertia = sum(mi * amu * (np.dot(x, x) * np.eye(3) - np.outer(x, x)) for mi, x in zip(m, rc))
    ev = np.linalg.eigvalsh(inertia)
    if linear:
        theta = h ** 2 / (8 * math.pi ** 2 * ev[2] * kb)
        s_rot = r * (math.log(temperature_k / theta) + 1.0)
    else:
        theta = h ** 2 / (8 * math.pi ** 2 * ev * kb)
        s_rot = r * (math.log(math.sqrt(math.pi) * temperature_k ** 1.5 / math.sqrt(np.prod(theta))) + 1.5)
    ds_rot = (s_rot + 1.5 * r * math.log(3.2)) - 2 * s_rot
    return -temperature_k * (ds_tr + ds_rot)


def test_tds_dimer_linear_molecule():
    pos = np.array([[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]])
    syms = ["O", "C", "O"]
    got = element_physics.compute_stat_mech_tdelta_s_dimer(pos, syms, temperature_k=373.15)
    assert got == pytest.approx(_ref_tds_dimer(pos, syms, 373.15, linear=True), abs=0.01)


def test_tds_dimer_nonlinear_molecule_unchanged():
    pos = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    syms = ["O", "H", "H"]
    got = element_physics.compute_stat_mech_tdelta_s_dimer(pos, syms, temperature_k=373.15)
    assert got == pytest.approx(_ref_tds_dimer(pos, syms, 373.15, linear=False), abs=0.01)


# 8. Placeholder values must be flagged, not silently stored as computed results
def test_phase2_bde_placeholder_is_flagged():
    n_atoms = 15  # NaOtBu with explicit H
    out = p2.compute_precursor_physical_features(NA_TBUO, _FailBelowN(n_atoms), frag_cache={})
    assert len(out["symbols"]) == n_atoms
    assert out["bde_mode"] == "default_unreactive"
    assert "bde_min" in out["fallback_fields"]
    assert out["is_fallback"] is True


# 9. eta5 dative Cp/pyrrolyl/pentadienyl (DB SMILES since 9e92f44) are anionic X ligands for redistribution
def test_redistribution_eta5_dative_pi_ligand_is_x_type():
    from rdkit import Chem
    from hapticity import cp_ligands
    from ligand_redistribution import enumerate_redistribution

    def species(rx):
        return [rx["heteroleptic_smiles"]] + [p["smiles"] for p in rx["products"]]

    cases = [  # (eta5 dative DB SMILES, eta1 depiction of the same complex, Cp-type rings per species)
        ("C[N](C)[Ti+]1234(<-[cH]5[cH]->1[cH]->2[cH-]->3[cH]->45)([N](C)C)[N](C)C",
         "CN(C)[Ti](N(C)C)(N(C)C)C1C=CC=C1", [1, 4, 0]),
        ("CC[c]12->[Ru+2]3456789(<-[cH]%10[cH]->3[cH]->4[n-]->5[cH]->6%10)<-[cH]([cH]->7[cH-]->81)[cH]->92",
         "CCC1=CC(C=C1)[Ru]n1cccc1", [2, 2, 2]),
    ]
    for dative, eta1, n_rings in cases:
        a, b = enumerate_redistribution(dative), enumerate_redistribution(eta1)
        assert a["applicable"] and b["applicable"], (a, b)
        assert (a["charge_group"], a["n_total"]) == (b["charge_group"], b["n_total"])
        assert sorted((p["ligand"], p["n"]) for p in a["products"]) == sorted((p["ligand"], p["n"]) for p in b["products"])
        for smi in species(a):
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None and not any(x.GetBondType() == Chem.BondType.DATIVE for x in mol.GetBonds()), smi
        found = sorted(len(cp_ligands(Chem.MolFromSmiles(x), element_physics.find_central_atom_intrinsic(Chem.MolFromSmiles(x))[0]))
                       for x in species(a))
        assert found == sorted(n_rings), (found, species(a))
    # acyclic pentadienyl (DMPD) becomes eta1 too and keeps its acyclic flag, so it stays out of the pi re-relaxation
    dmpd = enumerate_redistribution(
        "CC[c]12->[Ru+2]3456789(<-[CH2]=[C]->3(C)[CH]->4=[C]->5(C)[CH2-]->6)<-[cH]([cH]->7[cH-]->81)[cH]->92")
    assert dmpd["applicable"] and dmpd["n_total"] == 2
    assert "acyclic_pi_ligand_eta1" in run_ligand_redistribution._depiction_flags(dmpd["heteroleptic_smiles"])


# 10. permodel-prep adds starts for new pi species only; stored starts keep the geometry their results came from
def test_permodel_prep_keeps_existing_starts(tmp_path, monkeypatch):
    import json
    from rdkit import Chem
    from rdkit.Chem import AllChem

    old_smi = "CC1=CC=C[CH]1[Pt]([CH3])([CH3])[CH3]"
    new_smi = "C[N](C)[Ti]([CH]1C=CC=C1)([N](C)C)[N](C)C"
    mol = Chem.AddHs(Chem.MolFromSmiles(new_smi))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    src = tmp_path / "species.json"
    src.write_text(json.dumps({"species": [{"smiles": new_smi, "ok": True, "e_sevenn_ev": -1.0,
                                            "pos": mol.GetConformer().GetPositions().tolist()}]}))
    starts = tmp_path / "starts.json"
    kept = {"smiles": old_smi, "starts": [{"eta5_ligands": [], "marker": "stored"}]}
    starts.write_text(json.dumps({"reactions": ["OLD"], "species": [kept]}))
    monkeypatch.setattr(run_ligand_redistribution, "PERMODEL_STARTS", str(starts))
    monkeypatch.setattr(run_ligand_redistribution, "_pi_reactions", lambda: [
        {"id": "NEW", "heteroleptic_smiles": new_smi, "products": [{"smiles": old_smi}]}])
    run_ligand_redistribution.run_permodel_prep(str(src))  # old_smi is not in the eta1 source
    out = {x["smiles"]: x for x in json.loads(starts.read_text())["species"]}
    assert out[old_smi] == kept
    assert [st["eta5_ligands"] for st in out[new_smi]["starts"]] == [[], [0]]

class _SpinCalc(LennardJones):
    """LJ plus an energy that depends on the requested spin only (0.05 eV per atom for a singlet)."""

    def get_potential_energy(self, atoms=None, force_consistent=False):
        extra = 0.05 * len(atoms) if atoms.info["spin"] == 1 else 0.0
        return super().get_potential_energy(atoms, force_consistent) + extra


def test_open_shell_dimer_reference_has_the_spin_of_the_dimer():
    """Two doublets make a dimer calculated as a singlet; the spin offset must not count as interaction."""
    import run_dimer_ensemble_v2 as v2

    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.5]])
    lj = 4.0 * ((1 / 3.5) ** 12 - (1 / 3.5) ** 6) - 4.0 * ((1 / 10.0) ** 12 - (1 / 10.0) ** 6)
    got = v2._interaction_kcal(_SpinCalc(rc=10.0), ["H"], pos, True)  # one electron per half
    assert got == pytest.approx(lj * v2.EV_TO_KCAL, abs=1e-6)
    got = v2._interaction_kcal(_SpinCalc(rc=10.0), ["He"], pos, True)  # closed shell: halves
    assert got == pytest.approx(lj * v2.EV_TO_KCAL, abs=1e-6)


@pytest.mark.parametrize("e_second, kept", [(-2.0, "second"), (-0.5, "first")])
def test_monomer_that_lost_a_donor_keeps_the_lower_minimum(monkeypatch, e_second, kept):
    mol = p2.Chem.MolFromSmiles("Cl[Zn]Cl")
    calls = []

    def fake_relax(symbols, positions, calc, constraint=None, **kwargs):
        calls.append(constraint)
        return e_second, "second", 1, 0.0

    monkeypatch.setattr(p2, "relax_atoms_sevenn", fake_relax)
    got = p2.relax_bound_monomer(mol, ["Cl", "Zn", "Cl"], np.zeros((3, 3)), None, {1}, (-1.0, "first", 1, 0.0))
    assert got[1] == kept
    assert len(calls[0]) == 2 and calls[1] is None  # both Zn-Cl held, then released


# The physics flags did not separate failures from working compounds on the held-out set (2026-12-27)
def test_physics_flags_are_marked_as_not_validated():
    import json

    import mlip

    mark = "검증 안 됨"
    for fname in ("index.html", "synthetic_accessibility_report.html"):
        with open(os.path.join(PROJECT_ROOT, fname), encoding="utf-8") as fh:
            text = fh.read()
        for passage in ("다중 모델 합의 플래그", "SAPIENS 판정 성능 요약", "2차 3D uMLIP 리스크 플래그", "물리 리스크 플래그 — 판정 불변 진단",
                        "2차 물리 필터의 경고 플래그"):
            assert mark in text[text.index(passage):][:2000], (fname, passage)
    for name in ("fig01_vanilla_vs_sapis_209", "fig03_decision_space_209", "fig04_decision_space_option_b"):
        with open(os.path.join(PROJECT_ROOT, "docs", "architecture", f"pres_sec04_{name}.svg"), encoding="utf-8") as fh:
            assert mark in fh.read(), name
    with open(mlip.derived_path("umlip_ensemble_198.json"), encoding="utf-8") as fh:
        assert json.load(fh)["metadata"]["phys_risk_flags_status"].startswith("not validated")
