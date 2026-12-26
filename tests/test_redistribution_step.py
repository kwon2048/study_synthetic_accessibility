"""One-step ligand redistribution: reaction bookkeeping (no model is loaded)."""
import os
import sys
from collections import Counter

import numpy as np
import pytest
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmark"))
import run_redistribution_step as rs  # noqa: E402
from ligand_redistribution import enumerate_redistribution  # noqa: E402

REACTIONS = rs.reactions()


def _count(smiles):
    return Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())


@pytest.mark.parametrize("r", REACTIONS, ids=[r["name"] for r in REACTIONS])
def test_one_step_reaction_is_balanced(r):
    left, total = _count(r["heteroleptic_smiles"]), Counter()
    for p in r["products"]:
        for element, n in _count(p["smiles"]).items():
            total[element] += p["coef"] * n
    assert left == total


def test_tin_triamide_gives_the_reported_products():
    r = enumerate_redistribution("C[Sn](N(C)C)(N(C)C)N(C)C", one_step=True)
    expected = {Chem.CanonSmiles(s) for s in ("C[Sn](C)(N(C)C)N(C)C", "CN(C)[Sn](N(C)C)(N(C)C)N(C)C")}
    assert {Chem.CanonSmiles(p["smiles"]) for p in r["products"]} == expected


def test_one_step_equals_the_split_for_two_ligands():
    smiles = "CC1=CC=C[CH]1[Ru][CH]1C=CC=C1CC"
    products = [{(p["smiles"], p["coef"]) for p in enumerate_redistribution(smiles, one_step=s)["products"]} for s in (False, True)]
    assert products[0] == products[1]


def test_intact_allows_an_open_arm_but_no_lost_ligand():
    smiles = "[CH3][In]([CH3])[CH2]CCN(C)C"
    syms, pos = rs.rl._embed(smiles, 1)
    pos = np.array(pos)
    assert rs.intact(smiles, pos)
    from element_physics import close_kappa1_chelates

    mol = Chem.AddHs(Chem.MolFromSmiles(close_kappa1_chelates(smiles)))
    metal = mol.GetAtomWithIdx(syms.index("In"))
    methyl = next(a for a in metal.GetNeighbors() if a.GetSymbol() == "C" and a.GetTotalNumHs(includeNeighbors=True) == 3)
    group = [methyl.GetIdx()] + [a.GetIdx() for a in methyl.GetNeighbors() if a.GetSymbol() == "H"]
    pos[group] += 3.0 * (pos[methyl.GetIdx()] - pos[metal.GetIdx()])
    assert not rs.intact(smiles, pos)
