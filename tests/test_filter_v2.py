"""Filter v2 (scripts/benchmark/filter_v2.py): rules on made-up compounds, stored result on the matched series; no MLIP run."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "benchmark"))
import filter_v2 as v2  # noqa: E402


def _row(outcome="fail", t_loss=None, temp=100.0, reduction=None, metal="Cu", ligand="L", series="S", held=False, gate=()):
    return {"name": "x", "series": series, "outcome": outcome, "gate_reasons": list(gate), "metal": metal, "held": held,
            "t_loss_c": {} if t_loss is None else {ligand: t_loss}, "source_temp_c": temp,
            "reduction": None if reduction is None else dict(zip("abc", reduction))}


def test_loss_rule_needs_a_neutral_ligand_and_a_temperature():
    assert v2.loss_warning(_row(t_loss=50.0)) is True
    assert v2.loss_warning(_row(t_loss=150.0)) is False
    assert v2.loss_warning({**_row(), "t_loss_c": {"L": None}}) is False  # above 2000 K
    for r in (_row(), _row(t_loss=50.0, temp=None), _row(t_loss=50.0, held=True)):
        assert v2.loss_warning(r) is None


def test_held_is_the_verdict_unless_a_rule_warns():
    assert v2.verdict(_row(t_loss=50.0)) == ("warning", "loss")
    assert v2.verdict(_row(gate=["carboxylic_acid"])) == ("warning", "gate")
    assert v2.verdict(_row(t_loss=150.0))[0] == v2.verdict(_row())[0] == "held"


def test_reduction_rule_needs_all_models_one_metal_and_one_neutral_ligand():
    low, high = _row(t_loss=300.0, reduction=(-1, -2, -3)), _row(t_loss=300.0, reduction=(0, 0, 0))
    assert v2.compare(low, high) == (1, "reduction") and v2.compare(high, low) == (-1, "reduction")
    for other in (_row(t_loss=300.0, reduction=(0, 0, -4)), _row(t_loss=300.0, reduction=(0, 0, 0), ligand="M"),
                  _row(t_loss=300.0, reduction=(0, 0, 0), metal="Ag"), _row(t_loss=300.0)):
        assert v2.compare(low, other) == (0, "held")
    no_ligand = [_row(reduction=(-1, -2, -3)), _row(reduction=(0, 0, 0))]
    assert v2.compare(*no_ligand) == (0, "held")
    assert v2.compare(_row(t_loss=50.0, reduction=(5, 5, 5)), high) == (1, "loss")  # the loss rule goes first


def test_permutation_p_is_exact():
    rows = [_row("fail", 50.0)] * 2 + [_row("work", 150.0)] * 2
    assert v2.permutation_p(rows) == (4, pytest.approx(1 / 6))
    two = rows + [{**r, "series": "T"} for r in rows]
    assert v2.permutation_p(two) == (8, pytest.approx(1 / 36))
    assert v2.permutation_p([_row("fail"), _row("work")]) == (0, 1.0)  # nothing compared, nothing shown


def test_stored_result_on_the_matched_series():
    rows = [r for r in v2.load_series() if not r["held"]]
    warned = {o: sum(v2.verdict(r)[0] == "warning" for r in rows if r["outcome"] == o) for o in ("fail", "work")}
    assert warned == {"fail": 5, "work": 0}
    signs = [s for _, _, s, _ in v2.pairs(rows)]
    assert (len(signs), signs.count(1), signs.count(-1)) == (111, 14, 0)
    s, p = v2.permutation_p(rows)
    assert s == 14 and p < 0.05
