"""Outcomes of ALD with water as the only oxygen source (run_water_reactivity.py)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmark"))
import run_water_reactivity as wr  # noqa: E402


def _records(name):
    with open(os.path.join(ROOT, "database", "external", name), encoding="utf-8") as fh:
        return json.load(fh)["records"]


def test_records_follow_the_rules():
    rows = _records("water_reactivity.json")
    names = [r["name"] for r in rows]
    assert len(set(names)) == len(names)
    assert not set(names) & {r["name"] for r in _records("literature_holdout_set.json")}
    for r in rows:
        assert r["source"] and r["level"] in ("primary", "cited") and r["read"] in ("text", "excerpt")
        if r["outcome"] == "yes":
            assert r["gpc_A"] >= 0.2, r["name"]
        elif r["outcome"] == "no":
            assert r["gpc_A"] is None or r["gpc_A"] < 0.1, r["name"]
        else:
            assert r["outcome"] == "neither" and r["note"], r["name"]


def test_pairs_need_the_same_metal_and_oxidation_state():
    def rec(metal, ox, outcome):
        return {"metal": metal, "oxidation_state": ox, "outcome": outcome}

    rows = [rec("In", 1, "no"), rec("In", 3, "no"), rec("In", 3, "yes"), rec("Er", 3, "yes"), rec("Er", 3, "neither")]
    assert wr.pairs(rows) == [(rows[1], rows[2])]
