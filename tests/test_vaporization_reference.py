"""Measured vaporization data (database/external/vaporization_reference.json): drawings and derived 1 Torr temperatures."""
import json
import math
import os

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "database", "external", "vaporization_reference.json"), encoding="utf-8") as f:
    RECORDS = json.load(f)["records"]
TORR_PA = 133.322


def test_drawings_match_the_formula():
    assert len({r["name"] for r in RECORDS}) == len(RECORDS)
    for r in RECORDS:
        mol = Chem.MolFromSmiles(r["smiles"])
        assert CalcMolFormula(mol) == r["formula"] and Chem.GetFormalCharge(mol) == 0, r["name"]


@pytest.mark.parametrize("r", [r for r in RECORDS if r["t_1torr_k"] and r["t_1torr_basis"] != "TGA"], ids=lambda r: r["name"])
def test_one_torr_temperature_follows_from_the_measurement(r):
    if "points_k_pa" in r:  # one line through all points; the stored value uses the two points around 1 Torr
        t, p = np.array(r["points_k_pa"]).T
        slope, icept = np.polyfit(1 / t, np.log(p), 1)
        assert slope / (math.log(TORR_PA) - icept) == pytest.approx(r["t_1torr_k"], abs=1.0)
    elif "antoine_log10_bar_K" in r:
        a, b, c = r["antoine_log10_bar_K"]
        assert 1e5 * 10 ** (a - b / (r["t_1torr_k"] + c)) == pytest.approx(TORR_PA, rel=0.01)
    else:
        a, b = r["log10_torr"]
        assert 10 ** (a - b / r["t_1torr_k"]) == pytest.approx(1.0, rel=0.01)


def test_enthalpies_agree_with_the_slope_of_the_pressure():
    for r in RECORDS:
        if "antoine_log10_bar_K" in r and r["dh_use"]:
            _, b, c = r["antoine_log10_bar_K"]
            t = r["dh_t_k"]
            slope = 8.314462618e-3 * math.log(10) * b * t * t / (t + c) ** 2
            assert slope == pytest.approx(r["dh_kj"], rel=0.12), r["name"]
