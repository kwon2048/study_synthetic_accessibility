"""Cluster model of run_vaporization.py: dispersion, packing and extrapolation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_vaporization as rv  # noqa: E402


def d3_by_formula(at, p):
    """Two-body D3(BJ) written out from the published formula, kcal/mol."""
    from ase.units import Bohr

    x, z = at.positions / Bohr, at.numbers
    rcov, r4r2, c6ref, cnref = (np.asarray(t, float) for t in (p.rcov, p.r4r2, p.c6ab, p.cn_ref))
    r = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.diag([np.inf] * len(z))
    cn = (1 / (1 + np.exp(-16 * ((rcov[z][:, None] + rcov[z][None]) / r - 1)))).sum(1)
    e = 0.0
    for i in range(len(z)):
        for j in range(i):
            c6, a, b = c6ref[z[i], z[j]], cnref[z[i], z[j]], cnref[z[j], z[i]].T
            w = np.exp(-4 * ((a - cn[i]) ** 2 + (b - cn[j]) ** 2)) * (c6 > 0)
            c, q = (w * c6).sum() / w.sum(), 3 * r4r2[z[i]] * r4r2[z[j]]
            f = 0.4289 * np.sqrt(q) + 4.4407
            e -= c / (r[i, j] ** 6 + f**6) + 0.7875 * c * q / (r[i, j] ** 8 + f**8)
    return e * 627.5095


@pytest.mark.parametrize("name, shift", [("C6H6", 3.6), ("SiCl4", 5.0), ("CH4", 3.8)])
def test_d3_matches_the_formula_and_its_forces_the_energy(name, shift):
    pytest.importorskip("sevenn")
    pytest.importorskip("nvalchemiops")
    from ase.build import molecule

    at = molecule(name)
    other = at.copy()
    other.translate([0.3, 0.2, shift])
    at += other
    at.calc = rv.d3_calculator("cpu")
    assert at.get_potential_energy() * rv.KCAL == pytest.approx(d3_by_formula(at, at.calc.params), abs=0.01)
    f, e = at.get_forces()[0, 2], []
    for dz in (0.01, -0.02):
        at.positions[0, 2] += dz
        e.append(at.get_potential_energy())
    assert f == pytest.approx((e[1] - e[0]) / 0.02, abs=1e-3)


def test_extrapolation_finds_the_bulk_value():
    n = np.repeat([8, 16, 32], 3)
    bulk, se, slope = rv.extrapolate(n, 10 - 6 * n ** (-1 / 3))
    assert (bulk, se, slope) == (pytest.approx(10), pytest.approx(0, abs=1e-6), pytest.approx(6))


def test_packing_keeps_molecules_whole_and_apart_and_problems_are_seen():
    mono = np.array([[0, 0, 0], [0, 0, 1.1], [0, 1.0, -0.4]], float)
    pos = rv.pack(mono, 8, seed=1)
    mols = pos.reshape(8, 3, 3)
    assert min(np.linalg.norm(a[:, None] - b[None], axis=-1).min() for i, a in enumerate(mols) for b in mols[:i]) > 2.8
    syms = ["C", "H", "H"] * 8
    assert rv.problems(syms, pos, mono, 8)["broken"] == 0
    bad = pos.copy()
    bad[1] += bad[1] - bad[0]  # C-H bond twice as long
    bad[-3:] += 100.0
    assert rv.problems(syms, bad, mono, 8) == {"broken": 1, "detached": rv.problems(syms, pos, mono, 8)["detached"] + 1}


def test_core_energy_is_the_pair_energy_per_molecule():
    """Two atoms with one pair energy: each owns half of it."""
    from ase.calculators.lj import LennardJones

    pos = np.array([[0, 0, 0], [0, 0, 2 ** (1 / 6)]])
    at = rv._atoms(["Ar"] * 2, pos, LennardJones(rc=50.0, smooth=False))
    e = at.get_potential_energy()
    assert rv.core_energy(["Ar"] * 2, pos, 2, at.calc, e, 0.0) == pytest.approx(-e / 2)


def test_pull_points_to_the_center_and_leaves_the_energy():
    from ase.calculators.lj import LennardJones

    at = rv._atoms(["Ar"] * 2, np.array([[0, 0, 0], [0, 0, 60.0]]), LennardJones(rc=10.0))
    e = at.get_potential_energy()
    at.set_constraint(rv.Pull(0.01))
    assert at.get_forces()[:, 2] == pytest.approx([0.3, -0.3])
    assert at.get_potential_energy() == e
