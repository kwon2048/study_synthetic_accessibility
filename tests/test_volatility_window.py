"""Evaporation and decomposition temperatures of the matched series (run_volatility_window.py)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmark"))
import run_volatility_window as vw  # noqa: E402


def _records(name):
    with open(os.path.join(ROOT, "database", "external", name), encoding="utf-8") as fh:
        return json.load(fh)["records"]


def test_every_record_belongs_to_a_matched_compound():
    rows = _records("volatility_window.json")
    keys = [(r["series"], r["name"]) for r in rows]
    assert len(set(keys)) == len(keys)
    assert set(keys) <= {(r["series"], r["name"]) for r in _records("literature_matched_series_eval.json")}
    assert {q["kind"] for r in rows for q in r["t_vap"]} <= set(vw.VAP) and {q["kind"] for r in rows for q in r["t_dec"]} <= set(vw.DEC)


def _compound(vap, dec, limit=None, kind="onset"):
    return {"t_vap": [{"kind": kind, "c": vap}], "t_dec": [{"kind": "apart", "c": dec, **({"limit": limit} if limit else {})}]}


def test_limits_count_only_when_they_decide_the_order():
    fail = _compound(150, 160)
    assert vw.compare(fail, _compound(150, 200))["margin"] is True
    assert vw.compare(fail, _compound(150, 155))["margin"] is False
    assert vw.compare(fail, _compound(150, 200, ">"))["margin"] is True
    assert vw.compare(fail, _compound(150, 155, ">"))["margin"] is None
    assert vw.compare(fail, _compound(100, 200, kind="1 torr")) is None
