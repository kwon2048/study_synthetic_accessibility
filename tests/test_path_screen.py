"""H-transfer paths of run_path_screen.py: which atoms give and take the H."""
import os
import sys
from collections import Counter

import pytest

pytest.importorskip("rdkit")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_path_screen as ps  # noqa: E402


def kinds(name):
    return Counter((k[0], k[1]) for k in ps.paths(ps.molecule(name)))


@pytest.mark.parametrize("name, expected", [
    ("TMA", {("ligand", 1): 1}),
    ("GaEt3", {("ligand", 1): 1, ("ligand", 2): 1, ("metal", 2): 1}),
    ("TDMAT", {("ligand", 2): 1, ("metal", 2): 1}),
    ("TEOS", {("ligand", 2): 1, ("metal", 2): 1, ("ligand", 3): 1, ("own", 3): 1}),
    ("3DMAS", {("mh", 0): 1, ("ligand", 2): 1, ("metal", 2): 1}),
])
def test_paths_of_simple_molecules(name, expected):
    assert kinds(name) == expected


@pytest.mark.parametrize("name", [n for n, d in ps.DECOMPOSE.items() if d["reported"]])
def test_reported_path_is_enumerated(name):
    assert ps.DECOMPOSE[name]["reported"] in kinds(name)


@pytest.mark.parametrize("name", ["Pt[(CH2)3NMe2]2", "Pd[(CH2)3NMe2]2", "Ni[(CH2)3NMe2]2"])
def test_beta_h_of_the_alkyl_is_told_from_the_c_h_beside_n(name):
    mol = ps.molecule(name)
    assert Counter(ps.via(mol, v[0][0]) for k, v in ps.paths(mol).items() if k[0] == "metal") == {"C": 1, "N": 2}


def test_own_path_breaks_the_bond_next_to_the_acceptor():
    mol = ps.molecule("TEOS")
    (x, hs, acceptor, cut), *_ = next(v for k, v in ps.paths(mol).items() if k[0] == "own")
    assert cut[1] == acceptor and mol.GetAtomWithIdx(acceptor).GetSymbol() == "O"
    assert mol.GetBondBetweenAtoms(x, cut[0]) and mol.GetBondBetweenAtoms(*cut) and len(hs) == 3


def test_chelate_does_not_pass_h_to_its_own_ligand():
    mol = ps.molecule("Pt[(CH2)3NMe2]2")
    assert not any(k[0] == "own" for k in ps.paths(mol))
