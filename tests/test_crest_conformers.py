"""CREST conformer comparison: rotor count, bond check and candidate choice (no model, no WSL)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmark"))
import run_crest_conformers as cc  # noqa: E402

ACAC3 = "CC1=CC(C)=[O]->[Rh+3]23(<-[O]=C(C)C=C(C)[O-]->2)(<-[O]=C(C)C=C(C)[O-]->3)<-[O-]1"


@pytest.mark.parametrize("smiles, n", [
    ("CCO[Si](OCC)(OCC)OCC", 8),  # Si-O and O-C of each ethoxy
    ("CC(C)(C)O[Zr](OC(C)(C)C)(OC(C)(C)C)OC(C)(C)C", 4),  # the tBu top does not count
    (ACAC3, 0),  # chelate rings
])
def test_rotors(smiles, n):
    assert cc.rotors(smiles) == n


def test_same_bonds_sees_lost_and_new_bonds_but_not_agostic_h():
    syms = ["Zr", "O", "O", "H"]
    ref = np.array([[0, 0, 0], [2.0, 0, 0], [-2.0, 0, 0], [0, 3.0, 0]], dtype=float)
    lost, new, agostic = ref.copy(), ref.copy(), ref.copy()
    lost[1, 0] = 3.5
    new[1] = [-2.0, 1.4, 0]
    agostic[3, 1] = 2.1
    assert cc.same_bonds(syms, ref, ref + 1.0)
    assert not cc.same_bonds(syms, ref, lost)
    assert not cc.same_bonds(syms, ref, new)
    assert cc.same_bonds(syms, ref, agostic)


def test_same_bonds_ignores_a_short_contact_across_one_atom():
    """Pb-N-Si with Pb...Si at 1.1 x R_cov is still two bonds (GFN-FF closes this angle)."""
    syms = ["Pb", "N", "Si"]
    ref = np.array([[0, 0, 0], [2.2, 0, 0], [3.1, 1.5, 0]], dtype=float)
    closed = ref.copy()
    closed[2] = [2.35, 1.75, 0]
    assert np.linalg.norm(ref[2]) > 1.25 * 2.57 and np.linalg.norm(closed[2]) < 1.15 * 2.57  # units: A
    assert cc.same_bonds(syms, ref, closed)


def test_pick_keeps_the_lowest_and_reaches_the_highest():
    assert cc.pick(5) == list(range(5))
    idx = cc.pick(500)
    assert idx[:cc.N_CAND // 2] == list(range(cc.N_CAND // 2))
    assert idx[-1] == 499 and len(idx) == cc.N_CAND == len(set(idx))


def test_sample_is_closed_shell_and_in_range():
    recs = cc.sample()
    assert len(recs) >= 24
    assert all(r["center_atom"] not in cc.OPEN_SHELL and cc.rotors(r["relax_smiles"]) >= cc.MIN_ROTORS for r in recs)
    assert all(cc.same_bonds(r["relaxed_geoms"]["mono"]["symbols"], r["relaxed_geoms"]["mono"]["pos"], r["relaxed_geoms"]["mono"]["pos"]) for r in recs)


def test_compare_ignores_a_lower_structure_with_other_bonds():
    syms = ["Zr", "O", "O"]
    ref = np.array([[0, 0, 0], [2.0, 0, 0], [-2.0, 0, 0]], dtype=float)
    bent, broken = ref.copy(), ref.copy()
    bent[2] = [0, 2.0, 0]
    broken[1, 0] = 4.0
    r = cc.compare(syms, ref, {"ref": (0.0, ref), "c00": (-2.0, bent), "c01": (-50.0, broken)})
    assert (r["status"], r["lowest"], r["de_kcal_mol"], r["n_changed_bonds"]) == ("ok", "c00", -2.0, 1)
    assert cc.compare(syms, ref, {"ref": (0.0, broken), "c00": (-2.0, bent)})["status"] == "reference changed its bonds"
