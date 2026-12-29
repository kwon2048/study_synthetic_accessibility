"""Start structures and criteria of the barriers with water (scripts/benchmark/run_water_barriers.py)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_water_barriers as wb  # noqa: E402


class TestWaterBarriers(unittest.TestCase):
    def test_water_starts_put_h_between_o_and_the_ligand(self):
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        starts = wb.water_starts(list(syms), pos, "In")
        self.assertEqual(len(starts), 3 * wb.N_SITES)
        for s, p, o, h, x, _ in starts:
            self.assertEqual((s[o], s[h], s[x], len(s)), ("O", "H", "C", len(p)))
            self.assertAlmostEqual(np.linalg.norm(p[o] - p[h]), 1.25, places=6)
            self.assertLess(np.linalg.norm(p[x] - p[h]), 1.8)
            cos = (p[h] - p[o]) @ (p[h + 1] - p[o])  # H-O-H is open
            self.assertLess(cos, 0.3)

    def test_sides_and_irc_ends(self):
        x = np.array([[0.0, 0, 0], [2.2, 0, 0], [3.17, 0, 0], [0.0, 2.2, 0]])  # M, O, H, X
        self.assertEqual(wb.side(x, 1, 2, 3, 0, 2.1), "water")
        x[2] = [0.0, 3.3, 0]
        self.assertEqual(wb.side(x, 1, 2, 3, 0, 2.1), "product")
        self.assertIsNone(wb.side(x, 1, 2, 3, 0, 1.5))  # O is not on the metal
        self.assertTrue(wb.connects({"ends_donor_h_acceptor_h": [[2.68, 1.1], [0.97, 2.69]]}))
        self.assertFalse(wb.connects({"ends_donor_h_acceptor_h": [[0.99, 1.78], [0.99, 1.78]]}))

    def test_saddle_of_another_molecule_is_rejected(self):
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        syms, pos = list(syms), np.array(pos)
        mono, c = {"syms": syms, "pos": pos.tolist()}, syms.index("In")
        x, y = [i for i, s in enumerate(syms) if s == "C"][:2]
        for atom, ok in ((x, True), (y, False)):  # M-X may break, no other bond
            moved = pos.copy()
            group = [i for i in range(len(syms)) if i != c and np.linalg.norm(pos[i] - pos[atom]) < 1.3]
            moved[group] += 1.5 * (pos[atom] - pos[c]) / np.linalg.norm(pos[atom] - pos[c])
            self.assertEqual(wb.same_compound({"name": "InMe3", "acceptor": x, "syms": syms, "pos": moved.tolist()}, mono), ok)

    def test_half_life(self):
        # kT/h at 298.15 K = 6.212e12 1/s; Delta G‡ = 0 at 1 bar
        self.assertAlmostEqual(wb.half_life_s(0.0, 298.15, 1.0) * 6.212e12 / np.log(2), 1.0, places=3)

    def test_verdict(self):
        dg = {("SnEt4", 175.0): 50.0, ("Sn(NMe2)4", 175.0): 30.0, ("BiPh3", 150.0): 50.0, ("Bi(CH2SiMe3)3", 150.0): 50.0,
              ("Bi(OCMe2iPr)3", 150.0): 30.0, ("InMe3", 217.0): 40.0, ("SnEt4", 217.0): 50.0, ("BiPh3", 217.0): 50.0, ("Bi(CH2SiMe3)3", 217.0): 42.0}
        self.assertEqual(wb.verdict(dg), {"1": True, "2": False})  # 2 kcal/mol is below the margin
        self.assertEqual(wb.verdict({**dg, ("Bi(OCMe2iPr)3", 150.0): 60.0, ("InMe3", 217.0): 39.0}), {"1": False, "2": True})


if __name__ == "__main__":
    unittest.main()
