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
from element_physics import (_donor_pair_electron_count, chelate_groups, close_kappa1_chelates,  # noqa: E402
                             compute_coordination_state,
                             compute_intrinsic_topology, find_central_atom_intrinsic, hapto_groups,
                             is_coordination_center_atom, missing_donor_centers)
from hapticity import SIGMA_BOND_TOL, sigma_bond_deviation  # noqa: E402
from html_common import _plain_chelate_mol, render_mol2d_svg  # noqa: E402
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


AMD = "N(C(C)C)C(C)=NC(C)C"
DMAMP = "OC(C)(C)CN(C)C"


@pytest.mark.parametrize("smi, donors", [
    (f"[Ni]({AMD}){AMD}", "NNNN"),  # EXP_19
    ("CC(C)N=NN(C(C)C)[In](N(C(C)C)N=NC(C)C)N(C(C)C)N=NC(C)C", "NNNNNN"),  # EXT-ALD-137
    (f"[In]({DMAMP})({DMAMP}){DMAMP}", "NNNOOO"),  # EXT-ALD-183
    ("C[In](C)CCCN(C)C", "CCCN"),  # EXT-ALD-053
    ("C[In](C)N(C(C)(C)C)CC(C)(C)OC", "CCNO"),  # EXT-ALD-185
])
def test_other_kappa1_chelates_are_closed(smi, donors):
    """7net-omni puts the closed form up to 71 kcal/mol below the relaxed kappa1 drawing of the database."""
    closed = close_kappa1_chelates(smi)
    assert "".join(sorted(_donors(closed))) == donors
    assert Chem.GetFormalCharge(Chem.MolFromSmiles(closed)) == 0
    assert close_kappa1_chelates(closed) == closed


@pytest.mark.parametrize("smi", [
    "CN(C)CC[CH2][Ru+]1234(<-[C-]#[O+])(<-[C-]#[O+])<-[cH]5[cH]->1[cH]->2[cH-]->3[cH]->45",  # 18 e without the amine
    "CN(C(=O)C(F)(F)F)[Si](C)(C)C",  # MSTFA
    "CCC(C)N1C(C)=N(C(C)CC)->[Cu]N(C(C)CC)C(C)=N(C(C)CC)->[Cu]1",  # both N already bound, one Cu each
    "CCC(C)N=C(C)N(C(C)CC)[Cu]",  # Cu(I): the second N belongs to another Cu
])
def test_ligands_that_do_not_chelate_stay_open(smi):
    assert close_kappa1_chelates(smi) == smi


def _broken(mol, pos) -> list:
    """Donors that left any of the metals, and terminal dative ligands turned with a substituent to the metal."""
    pos = np.asarray(pos)
    out = []
    for atom in mol.GetAtoms():
        c = atom.GetIdx()
        if not is_coordination_center_atom(atom.GetSymbol(), atom.GetAtomicNum()):
            continue
        out += [f"{atom.GetSymbol()}{c}-{mol.GetAtomWithIdx(i).GetSymbol()}{i} lost" for i in p2.detached_donors(mol, pos, c)]
        pi_atoms = {i for g in hapto_groups(mol, c) for i in g}
        for b in atom.GetBonds():
            x = b.GetOtherAtom(atom)
            if b.GetBondType() != Chem.BondType.DATIVE or x.GetIdx() in pi_atoms:
                continue
            d = np.linalg.norm(pos[x.GetIdx()] - pos[c])
            out += [f"{atom.GetSymbol()}{c}-{x.GetSymbol()}{x.GetIdx()} flipped" for y in x.GetNeighbors()
                    if y.GetIdx() != c and np.linalg.norm(pos[y.GetIdx()] - pos[c]) < d]
    return out


@pytest.mark.parametrize("metal", ["Rh", "Ir"])
def test_bridged_pf3_dimer_starts_with_every_p_on_the_metal(metal):
    """ETKDG put two F of one PF3 nearer to the metal than its P; the relaxation then pushed that PF3 off."""
    smi = "F[P](F)(F)->[Rh]1(<-P(F)(F)F)Cl[Rh](<-P(F)(F)F)(<-P(F)(F)F)Cl1".replace("Rh", metal)
    for start in (p2.relax_start_geometry, shared_start_geometry):
        mol, pos = start(smi)[:2]
        assert _broken(mol, pos) == []


@pytest.mark.parametrize("smi", ["Cl[Mo](Cl)(Cl)(Cl)Cl", "Cl[Ta](Cl)(Cl)(Cl)Cl", "F[W](F)(F)(F)(F)F"])
def test_halide_start_keeps_the_ligands_apart(smi):
    """ETKDG put two Cl of MoCl5 at 1.47 A, and the relaxation dropped a Cl."""
    for start in (p2.relax_start_geometry, shared_start_geometry):
        mol, pos = start(smi)[:2]
        pos = np.asarray(pos)
        x = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in ("F", "Cl")]
        assert min(np.linalg.norm(pos[i] - pos[j]) for i in x for j in x if i < j) > 2.4  # units: A


@pytest.mark.parametrize("smi", [
    "C[C]12=[CH2]->[Ru]<-13(<-[C-]#[O+])(<-[C-]#[O+])(<-[C-]#[O+])<-[CH2]=[C]->32C",  # EXT-ALD-100
    "C[C]12=[CH2]->[Ru+2]<-1345678(<-[CH2]=[C]->3(C)[CH]->4=[C]->5(C)[CH2-]->6)<-[CH2-][C]->7(C)=[CH]->82",  # EXT-ALD-159
])
def test_open_pi_ligands_wrap_the_metal(smi):
    """An s-trans diene or S-shaped pentadienyl left its end carbons 3.1-4.1 A from Ru."""
    mol, pos = p2.relax_start_geometry(smi)
    c = find_central_atom_intrinsic(mol)[0]
    for group in hapto_groups(mol, c):
        ends = [i for i in group if sum(mol.GetBondBetweenAtoms(i, j) is not None for j in group if j != i) == 1]
        assert np.linalg.norm(pos[ends[0]] - pos[ends[1]]) < 3.1  # units: A; 3.6-3.7 s-trans, 5 fully extended


@pytest.mark.parametrize("smi, planar", [
    (r"[Cu](O/C(C)=C\C(C)=O)O/C(C)=C\C(C)=O", True),  # d9
    (r"[Co](O/C(C)=C\C(C)=O)O/C(C)=C\C(C)=O", False),  # d7
])
def test_four_coordinate_chelate_start_is_planar_for_copper(smi, planar):
    mol, pos = p2.relax_start_geometry(smi)
    center = mol.GetAtomWithIdx(find_central_atom_intrinsic(mol)[0])
    vec = np.array([pos[nb.GetIdx()] - pos[center.GetIdx()] for nb in center.GetNeighbors()])
    assert (np.linalg.svd(vec)[1][-1] < 1.0) == planar  # units: A; 2.2 for a tetrahedron


def test_lone_pair_chelate_starts_as_a_see_saw():
    """Sn(II), Pb(II): the neutral donors are trans, the anionic ones cis, next to the lone pair."""
    mol, pos = p2.relax_start_geometry(f"[Sn]({DMAMP}){DMAMP}")
    center = mol.GetAtomWithIdx(find_central_atom_intrinsic(mol)[0])
    unit = {s: [v / np.linalg.norm(v) for nb in center.GetNeighbors() if nb.GetSymbol() == s
                for v in [pos[nb.GetIdx()] - pos[center.GetIdx()]]] for s in "NO"}
    assert np.degrees(np.arccos(np.dot(*unit["N"]))) > 135.0
    assert np.degrees(np.arccos(np.dot(*unit["O"]))) < 120.0


def test_bridging_ligand_is_dissociated_as_a_whole():
    """[Cu(sBu-amd)]2: no single Cu-N bond splits a ligand off, and BDE_min fell back to 60 kcal/mol."""
    smi = "CCC(C)N1C(C)=N(C(C)CC)->[Cu]N(C(C)CC)C(C)=N(C(C)CC)->[Cu]1"
    out = p2.compute_precursor_physical_features(smi, LennardJones(sigma=1.0, epsilon=0.01, rc=4.0, smooth=True), frag_cache={})
    assert "bde_min" not in out["fallback_fields"]
    assert [sorted(len(f["symbols"]) for f in c["frags"]) for c in out["relaxed_geoms"]["cuts"]] == [[33, 35]]


@pytest.mark.parametrize("smi", [
    r"[Ga](O/C(C)=C\C(C)=O)(O/C(C)=C\C(C)=O)O/C(C)=C\C(C)=O",
    f"[In]({AMD})({AMD}){AMD}",
    f"[In]({DMAMP})({DMAMP}){DMAMP}",
    f"[Cu]({DMAMP}){DMAMP}",
    "[Ru](<-[C-]#[O+])(<-[C-]#[O+])(N(C(C)(C)C)C(C)=NC(C)(C)C)N(C(C)(C)C)C(C)=NC(C)(C)C",
])
def test_chelate_is_drawn_with_both_donors_and_no_overlap(smi):
    """The DB explorer draws the calculated chelate; RDKit's own layout put the third ligand on the metal."""
    mol = _plain_chelate_mol(smi)
    metal = next(a for a in mol.GetAtoms() if a.GetSymbol() in ("Ga", "In", "Cu", "Ru"))
    assert metal.GetDegree() == len(_donors(close_kappa1_chelates(smi)))
    assert all(a.GetFormalCharge() == 0 for a in (metal, *metal.GetNeighbors()) if a.GetSymbol() != "C")  # CO keeps [C-]#[O+]
    xy = mol.GetConformer().GetPositions()[:, :2]
    assert min(np.linalg.norm(xy[i] - xy[j]) for i in range(len(xy)) for j in range(i)) > 0.7  # bond length 1.5
    assert render_mol2d_svg(smi).startswith("<svg")


# In(dmamp)3: the longest In-N is 2.77 A in the feature monomer (limit 1.30 x R_cov = 2.769 A) and 2.75 A, 0.8 kcal/mol
# lower, in the dimer search
WEAK_ARM_IDS = {"EXT-ALD-183"}


def test_stored_monomers_keep_every_ligand():
    """No relaxed monomer behind the ensemble BDE or dimer energy lost or flipped a ligand, at any of its metals."""
    with open(mlip.derived_path("ensemble_relaxed_198.json"), encoding="utf-8") as fh:
        relaxed = json.load(fh)["records"]
    with open(mlip.derived_path("ensemble_geoms_198.json"), encoding="utf-8") as fh:
        smiles = {r["id"]: r["smiles"] for r in json.load(fh)["records"]}
    with open(mlip.derived_path("ensemble_dimer_v2.json"), encoding="utf-8") as fh:
        dimers = json.load(fh)["records"]
    bad = {}
    for rid, smi in smiles.items():
        if rid.startswith("NEG"):
            continue
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        for tag, pos in (("relaxed", relaxed[rid]["relaxed_geoms"]["mono"]["pos"]),
                         ("dimer search", dimers[rid][mlip.label()].get("mono_pos"))):
            if pos is not None and rid not in WEAK_ARM_IDS and _broken(mol, pos):
                bad[f"{rid} {tag}"] = _broken(mol, pos)
    assert bad == {}


def test_metal_is_the_center_of_a_silyl_metallocene():
    """Two SiMe3 groups on ruthenocene made Si the center, and the rings were embedded without the sandwich."""
    from element_physics import find_central_atom_intrinsic

    smi = ("C[Si](C)(C)[c]12->[Ru+2]3456789(<-[cH]1[cH]->3[cH-]->4[cH]->52)"
           "<-[c]1([Si](C)(C)C)[cH]->6[cH]->7[cH-]->8[cH]->91")
    mol = Chem.MolFromSmiles(smi)
    assert find_central_atom_intrinsic(mol)[1] == "Ru"
    assert find_central_atom_intrinsic(Chem.AddHs(mol))[1] == "Ru"


@pytest.mark.parametrize("smi, center", [
    (IR_ACAC3, "Ir"), (PD_HFAC2, "Pd"), (GA_ACAC3, "Ga"),
    ("C1=CC=C([Ru]C2=CC=CC2)C1", "Ru"),  # ruthenocene drawn with two eta1 rings
    ("Cc1cc(C)cc(C)c1->[W](<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+]", "W"),  # (mes)W(CO)3 drawn eta1
    ("CCN(CC)C(=S)S[Au](Cl)Cl", "Au"), (r"Cl[Ge]O/C(C)=C\C(C)=O", "Ge"),
    ("CC(C)(C)N=NN(C(C)(C)C)[Cu]", "Cu"),  # a dimer in reality, drawn as its one-coordinate half
])
def test_electron_poor_center_with_a_free_donor_is_reported(smi, center):
    assert [p.split()[0] for p in missing_donor_centers(smi)] == [center]


@pytest.mark.parametrize("smi", [
    close_kappa1_chelates(IR_ACAC3), close_kappa1_chelates(PD_HFAC2), close_kappa1_chelates(GA_ACAC3), RU_THD2_COD,
    r"CC(=O)/C=C(/C)O[Co]O/C(C)=C\C(C)=O",  # Co(acac)2: 15 electrons, but every donor is bound once closed
    "F[Ir](F)(F)(F)(F)F", "FP(F)(F)->[Au]Cl", "CC[Co](CC)(CC)CC", "C[Al](C)C", "CN(C)[Ti](N(C)C)(N(C)C)N(C)C",
    "CCC(C)N1C(C)=N(C(C)CC)->[Cu]N(C(C)CC)C(C)=N(C(C)CC)->[Cu]1",
])
def test_electron_poor_center_without_a_free_donor_is_accepted(smi):
    assert missing_donor_centers(close_kappa1_chelates(smi)) == []


@pytest.mark.parametrize("smi", [
    "[H][Ir](<-P(F)(F)F)(<-P(F)(F)F)(<-P(F)(F)F)<-P(F)(F)F",  # RDKit turns [H] into an implicit H
    "CC(C)(C)[c]12->[Ir-]3(<-[C-]#[O+])(<-[C-]#[O+])(<-[C-]#[O+])<-[c]1(C(C)(C)C)[c+]->32C(C)(C)C",  # C3R3+ gives 2
])
def test_donor_pair_count_of_hydride_and_cyclopropenyl_is_18(smi):
    mol = Chem.MolFromSmiles(smi)
    assert _donor_pair_electron_count(mol, find_central_atom_intrinsic(mol)[0]) == 18
