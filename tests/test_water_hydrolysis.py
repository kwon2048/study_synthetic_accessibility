"""Species, water placement and scoring of the reaction with water (scripts/benchmark/run_water_hydrolysis.py)."""
import json
import os
import sys
import unittest
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_water_hydrolysis as wh  # noqa: E402
from run_water_reactivity import DATA, pairs  # noqa: E402


def _atoms(smiles):
    from rdkit import Chem

    return Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())


class TestWaterHydrolysis(unittest.TestCase):
    def test_reactions_are_balanced(self):
        sp = {k: [_atoms(s) for s in v] for k, v in wh.species().items()}
        self.assertTrue(all(a == v[0] for v in sp.values() for a in v))  # isomers of one key
        for name, (metal, ligands) in wh.COMPOUNDS.items():
            for lig in set(ligands):
                self.assertEqual(sp[name][0] + sp["H-OH"][0], sp[f"{name} {lig}->OH"][0] + sp[f"H-{lig}"][0], name)

    def test_compounds_are_those_of_the_pairs(self):
        with open(DATA, encoding="utf-8") as fh:
            found = pairs(json.load(fh)["records"])
        self.assertEqual(set(wh.COMPOUNDS), {r["name"] for p in found for r in p})

    def test_water_goes_to_the_open_side(self):
        pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, -0.5], [-1.0, 1.7, -0.5], [-1.0, -1.7, -0.5]])  # pyramid open to +z
        d = wh.open_directions(["Bi", "C", "C", "C"], pos, 0, 2)
        self.assertGreater(d[0][2], 0.95)
        self.assertLess(d[0] @ d[1], 0.5)

    def test_terms_and_score(self):
        e = {"SnEt4": -10.0, "SnEt4 Et->OH": -9.0, "H-Et": -2.0, "H-OH": -1.5, "Sn(OH)4": -6.0}
        t = wh.terms(e, "SnEt4")  # no adduct found
        self.assertAlmostEqual(t["exchange"], 0.5 * wh.rl.EV_TO_KCAL)
        self.assertAlmostEqual(t["complete"], 0.5 * wh.rl.EV_TO_KCAL)
        self.assertEqual(t["binding"], 0.0)
        a, b = {"name": "failed"}, {"name": "working"}
        self.assertEqual(wh.score({"failed": 1.0, "working": -1.0}, [(a, b)]), (1, 1))
        self.assertEqual(wh.score({"failed": -1.0, "working": -1.0}, [(a, b)]), (0, 1))


if __name__ == "__main__":
    unittest.main()
