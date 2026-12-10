"""The ladder: budgeted tiers, kill bars and capped tuning."""
import numpy as np

import ladder
from moire.baselines import merge4_up, pixel_local
from moire.ideas import Idea
from moire.rust import rust_modes

IDENT = Idea("ident", lambda cfa: rust_modes([cfa])[0]["rust_pixel_local"], home=("colour_edges",),
             bar=lambda r: (True, "ok"))


def test_t1_on_base_passes_and_is_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    r = ladder.t1(IDENT)
    assert r["pass"] and r["seconds"] < 60
    assert len((tmp_path / "l.csv").read_text().splitlines()) == 1


def test_t1_fails_harmful_idea(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    bad = Idea("bad", lambda cfa: merge4_up(cfa) * 0.9, home=("colour_edges",), bar=lambda r: (True, ""))
    r = ladder.t1(bad)
    assert not r["pass"] and "sentinel" in r["reason"]


def test_t0_catches_unsafe_method(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    nan = Idea("nan", lambda cfa: cfa.v * np.nan, home=("colour_edges",), bar=lambda r: (True, ""))
    assert not ladder.t0(nan)["pass"]
    assert ladder.t0(Idea("pl", pixel_local, home=("colour_edges",), bar=lambda r: (True, "")))["pass"]


def test_tune_respects_eval_cap(monkeypatch):
    calls = []
    monkeypatch.setattr(ladder, "t1", lambda idea, params={}, **k: calls.append(params) or {"pass": True, "score": -len(calls)})
    ladder.tune(IDENT, [{"a": i} for i in range(6)])
    assert len(calls) <= 12


def test_tune_extends_past_an_edge(monkeypatch):
    calls = []

    def fake(idea, params={}, **k):
        calls.append(params)
        return {"pass": True, "score": params["a"]}  # bigger is better: winner sits on the top edge
    monkeypatch.setattr(ladder, "t1", fake)
    best = ladder.tune(IDENT, [{"a": a} for a in (1, 2, 4, 8, 16, 32)])
    assert any(p.get("a", 0) > 32 for p in calls) and best["a"] > 32
    assert len(calls) <= 12


def test_t1_home_only_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    r = ladder.t1(IDENT, home_only=True, quiet=True)
    assert r["pass"] and "t1-home" in (tmp_path / "l.csv").read_text()


def test_reference_follows_base_param(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    edge = Idea("edge", lambda cfa, base="rust_pixel_edge": rust_modes([cfa])[0][base],
                home=("colour_edges",), bar=lambda r: (True, ""))
    assert ladder.t1(edge, {"base": "rust_pixel_edge"}, quiet=True)["pass"]
