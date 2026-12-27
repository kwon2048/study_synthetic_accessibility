"""Checks of the measured set and of the criterion in run_ligand_loss_reference.py (no model is loaded)."""
import os
import sys

import pytest

BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import run_ligand_loss_reference as ref  # noqa: E402
import run_neutral_ligand_loss as loss  # noqa: E402


@pytest.mark.parametrize("rec", loss._read(ref.DATA)["records"], ids=lambda r: r["name"])
def test_lost_ligand_is_neutral_and_found(rec):
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles(rec["smiles"]))
    found = ref.ligand_atoms(mol, rec["lost_ligand"])
    assert len(found) == {"Fe(CO)5": 5, "Cr(CO)6": 6, "Mo(CO)6": 6, "W(CO)6": 6, "Ni(CO)4": 4, "Fe(CO)3(C2H4)2": 2, "Fe(CO)3(DMB)2": 2}.get(rec["name"], 1)
    formulas = [sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in f) for f in found]
    assert sorted(loss_formula(rec)) in formulas
    assert rec["uncertainty_kcal_mol"] > 0 and rec["source"]


def loss_formula(rec):
    """Formula of the lost ligand as run_neutral_ligand_loss.py sees it in the complex."""
    from rdkit import Chem

    want = sorted(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rec["lost_ligand"])).GetAtoms())
    return next(list(c.elements()) for c in loss.neutral_ligands(rec["smiles"]).values() if sorted(c.elements()) == want)


def _rows(calc):
    return [{"measured": m, "uncertainty": 1.0, "x": c} for m, c in zip((10.0, 15.0, 16.0, 40.0), calc)]


def test_criterion():
    exact = ref.criterion(_rows((10.0, 15.0, 16.0, 40.0)), "x")
    assert exact["passed"] and exact["mae"] == 0 and exact["close_pairs"] == 2  # 15 and 16 are equal within the error, 40 is far away
    assert not ref.criterion(_rows((14.0, 19.0, 20.0, 44.0)), "x")["passed"]  # right order, 4 kcal/mol too high
    wrong = ref.criterion(_rows((13.0, 12.5, 16.0, 40.0)), "x")
    assert wrong["mae"] < ref.MAX_MAE and wrong["right_order"] == 1 and not wrong["passed"]
