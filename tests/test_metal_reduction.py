"""Reaction bookkeeping of scripts/benchmark/run_metal_reduction.py (no model is loaded)."""
import os
import sys
from collections import Counter

import numpy as np
import pytest
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmark"))
import run_metal_reduction as mr  # noqa: E402

SPECIES = mr.species()


def _count(smiles):
    return Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())


def test_all_smiles_of_a_species_are_isomers():
    for key, smiles in SPECIES.items():
        assert len({tuple(sorted(_count(s).items())) for s in smiles}) == 1, key


@pytest.mark.parametrize("metal", ["Cu", "Ag"])
@pytest.mark.parametrize("lig", list(mr.LIGANDS))
def test_reactions_are_balanced(metal, lig):
    """With the atom count of one element in place of the energies, every reaction gives zero."""
    counts = {k: _count(s[0]) for k, s in SPECIES.items()}
    for element in ("C", "H", "O", "N", "F", metal):
        de = mr.reaction_energies({k: float(c[element]) for k, c in counts.items()}, float(element == metal), metal, lig)
        assert set(de) == ({"A", "B"} if metal == "Cu" and lig in mr.DIKETONATES else {"B"})
        assert all(abs(v) < 1e-9 for v in de.values()), (element, de)


@pytest.mark.parametrize("name", list(mr.USED))
def test_oxidation_of_the_used_precursors_is_balanced(name):
    metal, n_metal, neutral, coupled = mr.USED[name]
    counts = {k: _count(s[0]) for k, s in SPECIES.items()}
    for element in ("C", "H", "O", "N", "F", "P", "Si", metal):
        e = {k: float(c[element]) for k, c in counts.items()}
        for c in coupled:
            assert abs(mr.oxidation_energy(e, float(element == metal), name, n_metal, neutral, c)) < 1e-9, element


def test_bonds_kept_sees_a_lost_donor():
    mol = Chem.AddHs(Chem.MolFromSmiles("O->[Cu+]"))
    pos = np.array([[0.0, 0, 0], [2.0, 0, 0], [-0.6, 0.75, 0], [-0.6, -0.75, 0]])
    assert mr.bonds_kept(mol, pos)
    pos[1, 0] = 3.0
    assert not mr.bonds_kept(mol, pos)
