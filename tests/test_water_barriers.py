"""Start structures and criteria of the barriers with water (scripts/benchmark/run_water_barriers.py)."""
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_water_barriers as wb  # noqa: E402


class TestWaterBarriers(unittest.TestCase):
    def test_water_starts_put_h_between_o_and_the_ligand(self):
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        starts = wb.water_starts(list(syms), pos, "In", wb.bound_atoms("C[In](C)C", "In"))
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

    def test_cp_step_with_oh_beside_it(self):
        dg = {(n, ligs[0], t): 30.0 for n, (_, ligs, i) in wb.AFTER_OH.items() for t in (wb.temperature(i), wb.T_AFTER)}
        self.assertEqual(wb.after_oh(dg), {})  # the intact ones are missing
        dg.update({(i, ligs[0], wb.temperature(i)): 32.0 for _, ligs, i in wb.AFTER_OH.values()})
        dg.update({(n, wb.ALL[n][1][0], wb.T_AFTER): 40.0 for n in ("Ti(CpMe)(OH)3", "Ti(CpMe5)(OH)3")})
        self.assertEqual(wb.after_oh(dg)["criteria_met"], {"7": True, "8": True})
        dg["HfCp(OH)3", "Cp", 350.0] = 38.0  # the last Cp counts for 8, not for 7
        self.assertEqual(wb.after_oh(dg)["criteria_met"], {"7": True, "8": False})
        dg["ZrCp2Me2", "Cp", 350.0] = 39.1
        self.assertFalse(wb.after_oh(dg)["criteria_met"]["7"])

    def test_the_only_ligand_may_leave_the_metal(self):
        ring = [[r * np.cos(k * 0.4 * np.pi), r * np.sin(k * 0.4 * np.pi), 0.0] for r in (1.21, 2.29) for k in range(5)]
        mono, away = ({"syms": ["C"] * 5 + ["H"] * 5 + ["In"], "pos": [*ring, [0.0, 0.0, z]]} for z in (2.3, 4.0))
        self.assertTrue(wb.same_compound({"name": "InCp", "acceptor": 0, **away}, mono))

    def test_gate_can_be_written_to_the_checkpoint(self):
        self.assertEqual(json.dumps(wb.gate([[0.97, 3.0, 4.5], [2.0, 1.0, 2.1]], 2.0, np.float64(2.0))), "true")

    def test_bound_atoms_and_kinds_of_ligands(self):
        smiles = wb.wh.complex_smiles(*wb.wh.COMPOUNDS["Ti(NMe2)4"])
        syms, _ = wb.wh.embed(smiles, 1)
        self.assertEqual([syms[i] for i in wb.bound_atoms(smiles, "Ti")], ["N"] * 4)  # not the CH3 carbons 2.9 A away
        for name, atoms in (("Ti(CpMe5)(OMe)3", {"CpMe5": 5, "OMe": 3}), ("HfCp2Me2", {"Cp": 10, "Me": 2}), ("Hf(CpMe)2Me2", {"CpMe": 10, "Me": 2})):
            found = list(wb.ligands_of(name, wb.wh.complex_smiles(*wb.ALL[name])).values())
            self.assertEqual({lig: found.count(lig) for lig in found}, atoms)  # Cp and Me both bind by C
        for name in (*wb.COMPOUNDS, *wb.TEST, *wb.AFTER_OH):
            self.assertEqual(set(wb.ligands_of(name, wb.wh.complex_smiles(*wb.ALL[name])).values()), set(wb.ALL[name][1]), name)

    def test_extension_needs_the_margin_and_for_fe_and_ni_the_check_models(self):
        dg = {m: {(n, t): e for a, b, t in wb.EXTENSION for n, e in ((a, 40.0), (b, 30.0))} for m in (wb.wh.JUDGED, *wb.rl.OMOL_MODELS)}
        self.assertEqual(sum(wb.right(dg).values()), 8)
        for m in wb.rl.OMOL_MODELS:
            dg[m].update({("Fe(tBu2amd)2", 125.0): 38.0, ("Ti(OMe)4", 250.0): 38.0})
        dg[wb.wh.JUDGED]["Er(CpMe)3", 300.0] = 38.0
        self.assertEqual([k for k, v in wb.right(dg).items() if not v], ["Fe(tBu2amd)2 / FeCp2", "Er(CpMe)3 / Er(tBu2amd)3"])

    def test_saddle_at_the_top_of_a_band_needs_only_the_water_side(self):
        d = [1.01, 1.75, 2.74]
        self.assertTrue(wb.on_band(-1.0, -1.02, d, [1.05, 1.60, 2.90]))
        self.assertFalse(wb.on_band(-1.0, -1.10, d, d))  # 2.3 kcal/mol away
        self.assertFalse(wb.on_band(-1.0, -1.0, d, [1.01, 1.75, 2.25]))
        water, product = [0.99, 1.94], [1.8, 1.04]
        for ends, band, ok in (([water, water], True, True), ([water, water], False, False), ([water, product], False, True),
                               ([product, product], True, False)):
            self.assertEqual(wb.valid({"on_band": band}, {"ends_donor_h_acceptor_h": ends}), ok)

    def test_upper_limit_is_the_lowest_converged_band_of_a_compound_without_saddle(self):
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        mono = {"syms": list(syms), "pos": np.array(pos).tolist()}
        band = {"name": "InMe3", "ligand": "Me", "acceptor": 0, "syms": mono["syms"], "band_top_pos": mono["pos"], "ok": False}
        recs = [{**band, "band_top_ev": e, "neb": {"stop": stop}} for e, stop in ((-1.0, "fmax"), (-2.0, "fmax"), (-3.0, "max_steps"))]
        with mock.patch.object(wb.wh, "lowest", return_value={"InMe3": mono}), mock.patch.object(wb.cb, "_read", return_value=recs):
            with mock.patch.object(wb, "saddles", return_value={}):
                self.assertEqual({k: r["e_ev"] for k, r in wb.limits().items()}, {("InMe3", "Me"): -2.0})
            with mock.patch.object(wb, "saddles", return_value={("InMe3", "Me"): {}}):
                self.assertEqual(wb.limits(), {})

    def test_gate_joins_water_further_out_with_water_further_in_or_products(self):
        outside, inside, product = [0.97, 4.4, 5.92], [0.97, 2.83, 2.51], [1.61, 1.06, 2.18]
        for ends, d_mo, ok in (([outside, inside], 3.99, True), ([product, outside], 3.74, True), ([inside, product], 2.40, True),
                               ([outside, [0.97, 4.6, 5.85]], 4.8, False), ([product, product], 2.0, False)):
            self.assertEqual(wb.gate(ends, d_mo, 2.55), ok)
        self.assertEqual(wb.maxima([0.0, 2.0, 1.0, 3.0, -1.0, -0.5]), [3, 1])

    def test_a_maximum_without_a_saddle_above_the_saddles_found_leaves_the_path_unknown(self):
        band = [0.0, 3.0, 0.5, 2.0, -1.0, 1.0, -2.0]
        found = {1: {"e_ev": 1.5, "gate": True}, 3: {"e_ev": 1.8, "gate": True}, 5: None}
        self.assertEqual(wb.top_saddle(band, found.get), found[3])  # image 5 lies below it and does not matter
        self.assertIsNone(wb.top_saddle(band, {**found, 3: None}.get))  # image 3 lies above the saddle from image 1
        self.assertIsNone(wb.top_saddle(band, {**found, 3: {"e_ev": 1.8, "gate": False}}.get))
        self.assertIsNone(wb.top_saddle([0.0, -1.0, -2.0], found.get))

    def test_a_whole_path_replaces_saddles_inside_the_ligands(self):
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        mono = {"syms": list(syms), "pos": np.array(pos).tolist()}
        rec = {"name": "InMe3", "ligand": "Me", "acceptor": 0, "ok": True, **mono}
        ends = {"ends": [[0.97, 3.0, 4.5], [2.0, 1.0, 2.1]]}
        recs = [{**rec, "e_ev": -3.0, "start": "top"}, {**rec, **ends, "e_ev": -1.0, "start": "whole"}, {**rec, **ends, "e_ev": -2.0, "start": "whole"}]
        with mock.patch.object(wb.wh, "lowest", return_value={"InMe3": mono}), mock.patch.object(wb.cb, "_read", return_value=[]):
            for found, e in ((recs, -2.0), (recs[:1], -3.0)):
                with mock.patch.object(wb, "searched", return_value=found):
                    self.assertEqual(wb.saddles()["InMe3", "Me"]["e_ev"], e)

    def test_the_way_in_of_water_is_not_the_barrier_of_the_h_transfer(self):
        """The band of Hf(CpMe)2(OH)2 went from O-H 1.00 to 2.13 A in one step, so its H transfer, 8 kcal/mol higher, had no maximum."""
        syms, pos = wb.wh.embed("C[In](C)C", 1)
        mono = {"syms": list(syms), "pos": np.array(pos).tolist()}
        rec = {"name": "InMe3", "ligand": "Me", "acceptor": 0, "ok": True, **mono}
        way_in = {**rec, "e_ev": -2.0, "start": "whole", "ends": [[0.97, 4.4, 5.9], [0.99, 3.2, 2.3]]}
        transfer, reacts = {**rec, "e_ev": -1.0, "start": "top"}, {**rec, "ok": False, "why": "ends ['product', 'product']"}
        with mock.patch.object(wb.wh, "lowest", return_value={"InMe3": mono}), mock.patch.object(wb.cb, "_read", return_value=[]):
            for found, e in (([way_in, transfer], -1.0), ([way_in, {**transfer, "e_ev": -3.0}], -2.0), ([way_in, transfer, reacts], -2.0), ([way_in], None)):
                with mock.patch.object(wb, "searched", return_value=found):
                    self.assertEqual(wb.saddles().get(("InMe3", "Me"), {}).get("e_ev"), e)

    def test_limit_counts_only_judged_compounds(self):
        dg = {n: 20.0 for n in wb.TEST}
        self.assertEqual(wb.limit_test(dg)["criteria_met"], {"4": True, "5": False, "6": True})
        no = wb.limit_test(dg)["to_find"]
        self.assertFalse({"InCp", "Er(thd)3"} & set(no))
        dg.update({n: 35.0 for n in (*no[:3], "YCp3", "InCp")})
        self.assertEqual(wb.limit_test(dg)["criteria_met"], {"4": True, "5": True, "6": True})
        dg["MgCp2"] = 35.0
        self.assertEqual(wb.limit_test(dg)["wrongly_rejected"], ["MgCp2", "YCp3"])
        self.assertFalse(wb.limit_test(dg)["criteria_met"]["4"])

    def test_sandwich_of_a_new_metal_is_not_taken_for_a_free_ligand(self):
        syms, _ = wb.wh.embed(wb.wh.complex_smiles("Mg", ["Cp"] * 2), 1)
        self.assertEqual((len(syms), syms.count("Mg")), (21, 1))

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
