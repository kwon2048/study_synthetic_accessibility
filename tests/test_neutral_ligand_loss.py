"""Loss temperature of a neutral ligand (scripts/benchmark/run_neutral_ligand_loss.py); no MLIP run."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(PROJECT_ROOT, "scripts", "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import run_neutral_ligand_loss as nl  # noqa: E402


@pytest.mark.parametrize("smi, n_atoms", [
    ("C[Zn](C)<-O1CCCC1", [13]), ("C[In-](C)(C)[O+]1CCCC1", [13]),  # dative and charge-separated drawing
    ("[O+]#[C-]->[W](<-[C-]#[O+])(<-[C-]#[O+])(<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+]", [2]),
    ("FP(F)(F)->[Au]Cl", [4]), ("CN(C)[Ti](N(C)C)(N(C)C)N(C)C", []),
    ("CC1=CC(C)=[O]->[Ni+2]2(<-[O]=C(C)C=C(C)[O-]->2)<-[O-]1", []),  # anionic chelates
])
def test_neutral_ligands_are_told_from_anionic_ones(smi, n_atoms):
    assert [sum(f.values()) for f in nl.neutral_ligands(smi).values()] == n_atoms


def test_frequency_of_a_diatomic_matches_the_analytic_value():
    k, z = 100.0, np.zeros((6, 6))  # eV/A^2
    z[2, 2] = z[5, 5] = k
    z[2, 5] = z[5, 2] = -k
    m_c, m_o = 12.011, 15.999
    freqs = nl.frequencies(z, ["C", "O"], [[0, 0, 0], [0, 0, 1.128]])
    assert freqs == pytest.approx([521.4709 * np.sqrt(k * (m_c + m_o) / (m_c * m_o))], rel=1e-4)


def test_entropy_of_co_matches_the_reference():
    # NIST-JANAF: S(CO, 298.15 K, 1 bar) = 197.65 J/mol/K; H(298) - H(0) = 8.67 kJ/mol
    geom = {"symbols": ["C", "O"], "pos": [[0, 0, 0], [0, 0, 1.128]]}
    h, s = nl.thermal_terms(geom, [2143.0], 298.15)
    np.testing.assert_allclose(nl.quasi_rrho_terms(geom, [2143.0], 298.15), (h, s), rtol=1e-5)  # a stiff mode stays harmonic
    zpe = 0.5 * 2143.0 * 2.8591e-3  # kcal/mol
    assert s * 4184 == pytest.approx(197.65, abs=0.2)
    assert (h - zpe) * 4.184 == pytest.approx(8.67, abs=0.02)


def test_quasi_rrho_entropy_is_half_harmonic_half_free_rotor_at_100_cm1():
    # equations 3 to 8 of 10.1002/chem.201200497 with SI constants
    h, c, k, t = 6.62607015e-34, 2.99792458e10, 1.380649e-23, 298.15
    geom = {"symbols": list("OHH"), "pos": [[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]]}
    x = h * c * 100.0 / (k * t)
    harmonic = x / np.expm1(x) - np.log(-np.expm1(-x))
    b_av = float(np.mean(nl.Atoms(geom["symbols"], positions=geom["pos"]).get_moments_of_inertia())) * 1.66053907e-47
    mu = h / (8 * np.pi**2 * c * 100.0)
    rotor = 0.5 + np.log(np.sqrt(8 * np.pi**3 * (mu * b_av / (mu + b_av)) * k * t / h**2))
    raised, quasi = (f(geom, [100.0, 1600.0, 3700.0], t) for f in (nl.thermal_terms, nl.quasi_rrho_terms))
    assert quasi[0] == pytest.approx(raised[0], abs=1e-4)
    assert quasi[1] - raised[1] == pytest.approx(1.987204e-3 * 0.5 * (rotor - harmonic), abs=2e-6)
    without = nl.quasi_rrho_terms(geom, [-1000.0, 1600.0, 3700.0], t, saddle=True)  # the reaction coordinate does not count
    assert without == pytest.approx(nl.quasi_rrho_terms(geom, [-30.0, 1600.0, 3700.0], t, saddle=True))


def test_loss_temperature_is_half_dissociation():
    dh, ds = -2.0, 0.045
    t = nl.loss_temperature_c(30.0, lambda _t: (dh, ds)) + 273.15
    k_eq = np.exp(-(30.0 + dh - t * ds) / (1.987204e-3 * t))
    x = k_eq / (nl.PRESSURE_PA / 1e5)
    assert np.sqrt(x / (1 + x)) == pytest.approx(0.5, abs=0.01)
    assert nl.loss_temperature_c(-20.0, lambda _t: (dh, ds)) == -273.0


def test_stored_loss_temperatures_order_the_ce_and_tm_adducts_as_the_papers():
    with open(nl.OUT_PATH, encoding="utf-8") as fh:
        recs = {r["name"]: r for r in json.load(fh)["records"] if "source_temp_c" in r}
    assert len(recs) == 8
    for r in recs.values():
        if r["outcome"] in ("work", "fail"):
            assert (r["t_loss_median_c"] > r["source_temp_c"]) == (r["outcome"] == "work"), r["name"]
