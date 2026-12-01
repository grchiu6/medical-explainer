import json

import pytest

from models import gemini_flash as gf
from performance_eval.term_sft import gemini_json as gj


def test_parse_json_strips_fences():
    assert gj.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert gj.parse_json("nope") is None


def test_run_batches_resumes_without_rebilling(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "total_cost", lambda: 0.0)
    calls = []

    def call(p):
        calls.append(p)
        return '["x"]'

    out = tmp_path / "o.jsonl"
    batches = [("k1", "p1"), ("k2", "p2"), ("k3", "p3")]
    gj.run_batches(batches, call, out, gj.StageBudget(1.0))
    gj.run_batches(batches, call, out, gj.StageBudget(1.0))
    assert len(calls) == 3
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["key"] for r in recs] == ["k1", "k2", "k3"] and recs[0]["data"] == ["x"]


def test_run_batches_retries_once_then_null(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "total_cost", lambda: 0.0)
    calls = []

    def call(p):
        calls.append(p)
        return "x"

    out = tmp_path / "o.jsonl"
    gj.run_batches([("k", "p")], call, out, gj.StageBudget(1.0))
    assert len(calls) == 2
    assert json.loads(out.read_text())["data"] is None


def test_stage_budget_stops(monkeypatch):
    costs = iter([0.0, 1.3])
    monkeypatch.setattr(gf, "total_cost", lambda: next(costs))
    b = gj.StageBudget(1.2)
    with pytest.raises(gf.BudgetExceeded):
        b.check()


def test_projection_uses_this_runs_spend(tmp_path, monkeypatch, capsys):
    cost = {"v": 5.0}
    monkeypatch.setattr(gf, "total_cost", lambda: cost["v"])
    b = gj.StageBudget(10.0)
    b.start = 4.0  # $1 spent by an earlier run of the same stage

    def call(p):
        cost["v"] += 0.01
        return "[]"

    gj.run_batches([("a", "p"), ("b", "p")], call, tmp_path / "o.jsonl", b)
    assert "projected stage cost ≈ $1.020" in capsys.readouterr().out


def test_run_batches_parallel_writes_every_key_once(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "total_cost", lambda: 0.0)
    out = tmp_path / "o.jsonl"
    batches = [(f"k{i}", f"p{i}") for i in range(30)]
    gj.run_batches(batches, lambda p: f'["{p}"]', out, gj.StageBudget(1.0), workers=6)
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert sorted(r["key"] for r in recs) == sorted(k for k, _ in batches)
    assert all(r["data"] == ["p" + r["key"][1:]] for r in recs)


def test_parallel_cap_stop_keeps_finished_batches(tmp_path, monkeypatch):
    cost = {"v": 0.0}
    monkeypatch.setattr(gf, "total_cost", lambda: cost["v"])

    def call(p):
        cost["v"] += 0.1
        return "[1]"

    out = tmp_path / "o.jsonl"
    with pytest.raises(gf.BudgetExceeded):
        gj.run_batches([(f"k{i}", "p") for i in range(20)], call, out, gj.StageBudget(0.35), workers=2)
    n = len(out.read_text().splitlines())
    assert n == round(cost["v"] / 0.1)  # every billed batch was written
