"""Start structures and verdict of run_oligomer_size.py (no model)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_oligomer_size as ro  # noqa: E402

METALS_PER_DONOR = {"mono": [1], "ring2": [2] * 2, "ring3": [2] * 3, "ring4": [2] * 4, "ring6": [2] * 6, "cubane": [3] * 4,
                    "prism6": [3] * 6, "prism8": [3] * 8, "stack9": [3] * 6 + [4] * 3}


@pytest.mark.parametrize("name", ro.COMPOUNDS)
def test_start_structures(name):
    metal, hx, donor = ro.COMPOUNDS[name][:3]
    n_ligand = {ro.TBUO: 14, ro.TMSO: 14, ro.HMDS: 27}[hx]
    for core in ro.cores(donor):
        n = ro.size(core)
        syms, pos = ro.build(metal, hx, donor, core, 1)
        assert len(syms) == len(pos) == n * (1 + n_ligand) and syms.count(metal) == n
        assert ro.contacts(syms, pos, n, donor) == (METALS_PER_DONOR[core], True)
        d = np.linalg.norm(pos[:, None] - pos, axis=-1) + 9 * np.eye(len(pos))
        assert d.min() > 0.9, core


def test_verdict():
    assert ro.verdict({1: 0, 4: -50, 6: -45}, {1: 0, 4: -40, 6: -37}) == (4, False)
    assert ro.verdict({1: 0, 4: -50, 6: -50.5}, {1: 0, 4: -40, 6: -39}) == (4, True)
