"""Liquid box model of run_vaporization_liquid.py: periodic dispersion, start structure, MD protocol and verdict."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_vaporization as rv  # noqa: E402
import run_vaporization_liquid as vl  # noqa: E402


def test_periodic_d3_sees_neighbours_across_the_boundary_and_its_stress_the_energy():
    pytest.importorskip("sevenn")
    pytest.importorskip("nvalchemiops")
    from ase.build import molecule

    calc, free = rv.d3_calculator("cpu"), molecule("SiCl4")
    other = free.copy()
    other.translate([0.3, 0.2, 5.0])
    free += other
    free.calc = calc
    e, f = free.get_potential_energy(), free.get_forces()
    box = free.copy()
    box.set_cell([60.0] * 3)
    box.pbc = True
    box.positions[:5, 2] += 60.0  # the first molecule through the boundary
    box.calc = calc
    assert box.get_potential_energy() == pytest.approx(e, abs=1e-5)
    assert box.get_forces() == pytest.approx(f, abs=1e-5)
    box.set_cell([9.0, 9.5, 11.0])
    v, stress, energies = box.get_volume(), box.get_stress(), []
    for h in (1e-3, -1e-3):
        b = box.copy()
        b.set_cell(box.cell.array * [[1], [1], [1 + h]], scale_atoms=True)
        b.calc = calc
        energies.append(b.get_potential_energy())
    assert stress[2] == pytest.approx((energies[0] - energies[1]) / (2e-3 * v), rel=0.02)


def test_start_box_has_whole_molecules_that_do_not_touch():
    mono = np.array([[0, 0, 0], [0, 0, 1.1], [0, 1.0, -0.4]], float)
    at = vl.lattice(["C", "H", "H"], mono, 12, seed=1)
    d = at.get_all_distances(mic=True)
    who = np.repeat(np.arange(12), 3)
    assert d[who[:, None] != who[None]].min() > 2.0
    assert rv.problems(at.get_chemical_symbols(), at.positions, mono, 12)["broken"] == 0
    assert set(at.get_masses()[at.numbers == 1]) == {4.0}


def test_md_gives_the_classical_energy_of_a_harmonic_bond():
    """One harmonic bond holds kT/2 of potential energy, whatever the masses are."""
    from ase.calculators.calculator import Calculator

    class Bonds(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            v = atoms.positions[1::2] - atoms.positions[::2]
            r = np.linalg.norm(v, axis=1, keepdims=True)
            f = np.empty((len(atoms), 3))
            f[::2], f[1::2] = 20.0 * (r - 1) * v / r, -20.0 * (r - 1) * v / r
            self.results = {"energy": float(10.0 * ((r - 1) ** 2).sum()), "forces": f}

    at = vl.lattice(["C", "H"], np.array([[0, 0, 0], [0, 0, 1.0]]), 216, 1, spacing=40.0)
    at.pbc, at.calc = False, Bonds()
    u, _, _ = vl.simulate(at, 216, 1, [(3.0, 300.0, None), (10.0, 300.0, None)])
    assert len(u) == 100
    assert np.mean(u) == pytest.approx(0.5 * 8.617333e-5 * 300, rel=0.05)


def test_verdict_needs_valid_runs_size_and_accuracy():
    def rows(small=9.0, big=10.0, valid=True):
        return [{"name": "X", "n": 12, "dh": small, "dh_measured": 8.0, "valid": True}, {"name": "X", "n": 24, "dh": big, "dh_measured": 8.0, "valid": valid}]

    assert vl.judge(rows()) == {"size_difference": {"X": 1.0}, "mean_abs_error": 2.0, "passed": True}
    assert not vl.judge(rows(valid=False))["passed"]
    assert not vl.judge(rows(small=7.5))["passed"]
    assert not vl.judge(rows(small=13.0, big=13.5))["passed"]


def test_temperature_uses_the_entropy_of_the_other_compounds():
    t = vl.temperatures([10.0, 12.0, 9.0], [10.0, 10.0, 8.0], [250.0, 200.0, 200.0])  # entropies 0.04, 0.05, 0.04
    assert t == pytest.approx([10 / 0.045, 12 / 0.04, 9 / 0.045])


def test_gas_formula_counts_half_rt_per_vibration():
    assert vl.gas_energy(0.0, 5, 300.0) == pytest.approx(4.5 * 1.987204e-3 * 300)


def test_fit_leaves_the_compound_out():
    dh = np.array([8.0, 10.0, 12.0, 15.0])
    (b, a), loo = vl.fitted(dh, 140 + 10 * dh)
    assert (a, b) == pytest.approx((140, 10)) and loo == pytest.approx(140 + 10 * dh)
    _, loo = vl.fitted(dh, 140 + 10 * dh + [0, 0, 0, 50])
    assert loo[3] == pytest.approx(290)  # its own value has no effect
