"""Judging by the difference to molecules in use (run_reference_relative.py), on made-up numbers."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import run_reference_relative as rr  # noqa: E402


def _row(name, metal, outcome, bde):
    return {"name": name, "metal": metal, "outcome": outcome, "bde": bde}


ROWS = [_row("a", "Ru", "fail", 60.0), _row("b", "Ru", "work", 80.0), _row("c", "Ag", "fail", 20.0), _row("d", "Ag", "work", 40.0)]
REFS = {"Ru": [75.0, 80.0, 90.0], "Ag": [35.0, 40.0, 50.0]}


def test_auroc_counts_ties_half():
    assert rr.auroc([1, 2], [2, 3]) == (1 + 1 + 0.5 + 1) / 4


def test_reference_removes_the_offset_between_metals():
    s = rr.score(ROWS, lambda r, k: REFS[r["metal"]], "bde", 3)
    assert s["auroc_abs"] == 0.75 and s["auroc_rel"] == 1.0
    assert s["flag"] == [1, 0] and s["rule"] == [2, 0]


def test_no_verdict_without_enough_references():
    s = rr.score(ROWS, lambda r, k: REFS["Ru"] if r["metal"] == "Ru" else [40.0], "bde", 3)
    assert (s["n_fail"], s["n_work"], s["metals"]) == (1, 1, ["Ru"])
