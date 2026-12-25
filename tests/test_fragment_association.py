"""Structure handling of scripts/benchmark/run_fragment_association.py (no model is loaded)."""
import os
import sys

import numpy as np
import pytest
from ase.data import atomic_numbers, covalent_radii
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmark"))
from run_fragment_association import bridged_dimer_starts, fragment_smiles, ligands_intact  # noqa: E402

CU_ACAC = "CC1=CC(C)=[O]->[Cu][O]1"
TM_ACAC_WATER = ("CC1=CC(C)=[O]->[Tm+3]23(<-[OH2])(<-[O]=C(C)C=C(C)[O-]->2)(<-[O]=C(C)C=C(C)[O-]->3)<-[O-]1")


def _formula(smiles):
    return Chem.rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))


def test_fragment_smiles_removes_one_ligand():
    assert _formula(fragment_smiles("C[Zn](C)<-O1CCCC1", "C1CCOC1")) == "C2H6Zn"
    pf3 = "F[P](F)(F)->[Ni](<-[P](F)(F)F)(<-[P](F)(F)F)<-[P](F)(F)F"
    assert _formula(fragment_smiles(pf3, "FP(F)F")) == "F9NiP3"
    with pytest.raises(ValueError):
        fragment_smiles(pf3, "O")


@pytest.mark.parametrize("smiles, metal, n_own", [(CU_ACAC, "Cu", 2), (TM_ACAC_WATER, "Tm", 7)])
def test_bridged_start_shares_an_anionic_donor(smiles, metal, n_own):
    syms, c, starts = bridged_dimer_starts(smiles, range(1, 5))
    n = len(syms)
    assert syms[c] == metal and len(starts) == 4
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    water = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs(includeNeighbors=True) == 2}
    r_mo = 1.1 * (covalent_radii[atomic_numbers[metal]] + covalent_radii[8])  # bounds: at most 1.06
    for _, x in starts:
        near = [[j for j in range(2 * n) if (syms * 2)[j] == "O" and np.linalg.norm(x[m] - x[j]) < r_mo] for m in (c, c + n)]
        foreign = [[j for j in near[0] if j >= n], [j for j in near[1] if j < n]]
        assert all(foreign) and all(len(k) > n_own for k in near)
        assert any(j - n not in water for j in foreign[0]) and any(j not in water for j in foreign[1])
        assert np.linalg.norm(x[c] - x[c + n]) < 4.6
        assert min(np.linalg.norm(x[i] - x[j]) for i in range(2 * n) for j in range(i)) > 0.9


def test_ligands_intact_ignores_metal_bonds_only():
    syms, pos = ["Zn", "O", "H"], np.array([[0.0, 0, 0], [1.9, 0, 0], [2.86, 0, 0]])
    start = np.vstack([pos, pos + [0, 8.0, 0]])
    moved = start.copy()
    moved[1:3, 0] += 2.0  # the ligand leaves the metal
    assert ligands_intact(syms, moved, 0, start)
    moved[2, 0] += 1.0  # the O-H bond breaks
    assert not ligands_intact(syms, moved, 0, start)
