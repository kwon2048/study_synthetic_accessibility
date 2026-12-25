"""Chelates drawn kappa1 are closed to kappa2, and a chelating ligand is dissociated as a whole.

Uses the ASE Lennard-Jones calculator (control flow only, not physical values).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
from ase.calculators.lj import LennardJones
from ase.data import covalent_radii
from rdkit import Chem

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(PROJECT_ROOT, "scripts", "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import mlip  # noqa: E402
import run_phase2_sevenn_features as p2  # noqa: E402
from element_physics import (chelate_groups, close_kappa1_chelates, compute_coordination_state,  # noqa: E402
                             compute_intrinsic_topology, find_central_atom_intrinsic, hapto_groups)
from hapticity import SIGMA_BOND_TOL, sigma_bond_deviation  # noqa: E402
from run_umlip_ensemble_198 import shared_start_geometry  # noqa: E402

IR_ACAC3 = r"CC(=O)/C=C(\C)/O[Ir](O/C(C)=C\C(C)=O)O/C(C)=C\C(C)=O"  # EXT-ALD-127; first arm drawn E
PD_HFAC2 = r"[Pd](O/C(C(F)(F)F)=C\C(=O)C(F)(F)F)O/C(C(F)(F)F)=C\C(=O)C(F)(F)F"  # EXT-ALD-099
GA_ACAC3 = IR_ACAC3.replace("[Ir]", "[Ga]")  # EXT-ALD-130
RU_THD2_COD = (r"CC(C)(C)C(=O)/C=C(/[O][Ru]123([O]/C(=C/C(=O)C(C)(C)C)C(C)(C)C)"
               r"<-[CH]4=[CH]->1CC[CH]->2=[CH]->3CC4)C(C)(C)C")  # EXT-ALD-201
TM_TFAA3_DME = r"C[O]->1CC[O](C)->[Tm]1(O/C(C)=C\C(=O)C(F)(F)F)(O/C(C)=C\C(=O)C(F)(F)F)O/C(C)=C\C(=O)C(F)(F)F"


def _donors(smiles: str) -> list:
    mol = Chem.MolFromSmiles(smiles)
    return [nb.GetSymbol() for nb in mol.GetAtomWithIdx(find_central_atom_intrinsic(mol)[0]).GetNeighbors()]


@pytest.mark.parametrize("smi, n_donors, n_ve", [(IR_ACAC3, 6, 18), (PD_HFAC2, 4, 16), (GA_ACAC3, 6, 12)])
def test_kappa1_diketonates_are_closed(smi, n_donors, n_ve):
    closed = close_kappa1_chelates(smi)
    assert _donors(closed) == ["O"] * n_donors
    mol = Chem.MolFromSmiles(closed)
    assert Chem.GetFormalCharge(mol) == 0
    assert compute_coordination_state(mol, find_central_atom_intrinsic(mol)[0])["n_ve"] == n_ve
    # an E arm cannot reach the metal, so the drawn C=C direction must be dropped
    assert "/" not in closed and "\\" not in closed
    assert close_kappa1_chelates(closed) == closed


@pytest.mark.parametrize("smi", [
    "CC(C)O[Ti](OC(C)C)(OC(C)C)OC(C)C",
    "CN(C)[Ti](N(C)C)(N(C)C)N(C)C",
    r"C/C=C/C[Si](C)(C)C",
])
def test_molecules_without_an_open_chelate_are_unchanged(smi):
    assert close_kappa1_chelates(smi) == smi


def test_chelate_groups_cover_anionic_and_neutral_chelates():
    mol = Chem.MolFromSmiles(close_kappa1_chelates(TM_TFAA3_DME))
    groups = chelate_groups(mol, find_central_atom_intrinsic(mol)[0])
    assert [len(g) for g in groups] == [2, 2, 2, 2]
    kappa1 = Chem.MolFromSmiles(IR_ACAC3)
    assert chelate_groups(kappa1, find_central_atom_intrinsic(kappa1)[0]) == []


@pytest.mark.parametrize("smi, trans_deg", [(IR_ACAC3, 170.0), (PD_HFAC2, 170.0), (TM_TFAA3_DME, 0.0)])
def test_start_geometry_puts_every_chelate_donor_on_the_metal(smi, trans_deg):
    """ETKDG alone gave trans O-Ir-O angles of 113-175 deg, and the relaxation dropped one O of Ir(acac)3."""
    mol, pos = p2.relax_start_geometry(close_kappa1_chelates(smi))
    center = mol.GetAtomWithIdx(find_central_atom_intrinsic(mol)[0])
    donors = [nb.GetIdx() for nb in center.GetNeighbors()]
    vec = pos[donors] - pos[center.GetIdx()]
    dist = np.linalg.norm(vec, axis=1)
    r_sum = np.array([covalent_radii[center.GetAtomicNum()] + covalent_radii[mol.GetAtomWithIdx(i).GetAtomicNum()]
                      for i in donors])
    assert np.all(np.abs(dist / r_sum - 1.0) < 0.1)
    unit = vec / dist[:, None]
    assert np.all(np.degrees(np.arccos(np.clip((unit @ unit.T).min(axis=1), -1.0, 1.0))) > trans_deg)


@pytest.mark.parametrize("smi, ligand_sizes", [(close_kappa1_chelates(IR_ACAC3), {14}), (TM_TFAA3_DME, {16, 14})])
def test_chelate_bde_removes_the_whole_ligand(smi, ligand_sizes):
    """Ring perception ignores dative bonds, so M-O of a closed chelate was split into [all, none] atoms,
    skipped, and BDE_min fell back to the 60 kcal/mol placeholder."""
    out = p2.compute_precursor_physical_features(smi, LennardJones(sigma=1.0, epsilon=0.01, rc=4.0, smooth=True), frag_cache={})
    assert "bde_min" not in out["fallback_fields"]
    cuts = out["relaxed_geoms"]["cuts"]
    n_total = len(out["symbols"])
    assert all(sum(len(f["symbols"]) for f in c["frags"]) == n_total for c in cuts)
    assert {len(f["symbols"]) for c in cuts for f in c["frags"]} >= ligand_sizes


def test_kappa1_input_is_relaxed_as_the_closed_chelate():
    """The feature scripts pass the kappa1 SMILES of the database; geometry and provenance use the closed one."""
    out = p2.compute_precursor_physical_features(PD_HFAC2, LennardJones(sigma=1.0, epsilon=0.01, rc=4.0, smooth=True), frag_cache={})
    closed = close_kappa1_chelates(PD_HFAC2)
    assert out["relax_smiles"] == closed
    mol, pos = p2.relax_start_geometry(closed)
    assert out["start_hash"] == p2.start_geometry_hash([a.GetSymbol() for a in mol.GetAtoms()], pos)


def test_stored_ensemble_geometries_are_closed():
    """No stored ensemble geometry keeps an open diketonate, and its atoms are in the order of its SMILES (the
    dimer search looks the metal up by that index)."""
    with open(mlip.derived_path("ensemble_geoms_198.json"), encoding="utf-8") as fh:
        records = json.load(fh)["records"]
    assert [r["id"] for r in records if close_kappa1_chelates(r["smiles"]) != r["smiles"]] == []
    for r in records:
        mol = Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
        assert [a.GetSymbol() for a in mol.GetAtoms()] == r["syms"], r["id"]


@pytest.mark.parametrize("smi, n_chelates", [(GA_ACAC3, 3), (RU_THD2_COD, 2)])
def test_start_donor_distances_and_chelate_count(smi, n_chelates):
    """The first seed left Ga-O at 0.82 x R_cov, and the pi-ligand embed left Ru-O of Ru(thd)2(cod) at 1.17-1.37 x.
    Ring perception leaves out rings closed by a dative bond, so these chelates were counted as 0."""
    closed = close_kappa1_chelates(smi)
    assert compute_intrinsic_topology(closed)["chelate_ring_count"] == n_chelates
    for start in (p2.relax_start_geometry, shared_start_geometry):
        mol, pos = start(closed)[:2]
        center = find_central_atom_intrinsic(mol)[0]
        pi_atoms = {i for g in hapto_groups(mol, center) for i in g}
        assert sigma_bond_deviation(mol, center, np.asarray(pos), pi_atoms) <= SIGMA_BOND_TOL
