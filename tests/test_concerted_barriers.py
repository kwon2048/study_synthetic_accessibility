"""Reaction paths and saddle thermochemistry of run_concerted_barriers.py (no model)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_concerted_barriers as cb  # noqa: E402

# ordered (donor carbon, acceptor) pairs
N_TRANSFERS = {("TiNp4", "alpha"): 12, ("TiNp4", "gamma"): 36, ("CpTaNp2Cl2", "alpha"): 2, ("CpTaNp2Cl2", "gamma"): 6,
               ("W(CSiMe3)Np3", "carbyne"): 3, ("Cp*2TiMe2", "alpha"): 2, ("Cp*2TiMe2", "ring"): 20,
               ("Cp*2Hf(CH2Ph)2", "alpha"): 2, ("Cp*2Hf(CH2Ph)2", "ring"): 20, ("Cp*2Hf(CH2Ph)2", "ortho"): 4,
               ("Pt[(CH2)3NMe2]2", "beta"): 2}


@pytest.mark.parametrize("name,path", list(N_TRANSFERS))
def test_transfers(name, path):
    mol = cb.molecule(name)
    out = cb.transfers(mol, path)
    assert len(out) == N_TRANSFERS[(name, path)]
    m = cb._metal(mol)
    for donor, hs, acceptor, n_off in out:
        assert hs and all(mol.GetBondBetweenAtoms(donor, h) for h in hs)
        assert (acceptor == m) == (path == "beta")
        if n_off is not None:  # N of the ligand that gives the H
            assert mol.GetAtomWithIdx(n_off).GetSymbol() == "N"
            from rdkit import Chem
            assert m not in Chem.GetShortestPath(mol, donor, n_off)


def test_every_path_is_covered():
    assert set(N_TRANSFERS) == {(n, p) for n, r in cb.REACTIONS.items() for p in r["paths"]}


def test_atom_order_of_embedding_matches_the_molecule():
    syms, pos = cb.embed("Pt[(CH2)3NMe2]2", 1)
    assert syms == [a.GetSymbol() for a in cb.molecule("Pt[(CH2)3NMe2]2").GetAtoms()] and len(pos) == len(syms)


def test_saddle_terms_leave_out_the_imaginary_mode():
    from ase import units

    from run_neutral_ligand_loss import EV_TO_KCAL, thermal_terms

    pos = [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
    t, real = 400.0, np.array([1600.0, 3700.0])
    h, s = cb.saddle_terms({"syms": list("OHH"), "pos": pos, "freqs_cm": [-1200.0, *real]}, t)
    # a very stiff extra mode has no thermal share: only its zero-point energy has to be taken out
    h2, s2 = thermal_terms({"symbols": list("OHH"), "pos": pos}, np.array([1e5, *real]), t)
    assert h == pytest.approx(h2 - EV_TO_KCAL * 0.5e5 * units.invcm, abs=1e-6)
    assert s == pytest.approx(s2, abs=1e-9)
