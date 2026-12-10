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


def test_idea_sentinels_override(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    idea = Idea("own", lambda cfa: rust_modes([cfa])[0]["rust_pixel_local"], home=("grey_ramps",),
                bar=lambda r: (True, ""), sentinels=("s_colour_edges",))
    r = ladder.t1(idea, quiet=True)
    assert set(r["results"]) == {"grey_ramps", "s_colour_edges"}


def test_t0_tone_changing_idea_checks_flatness(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    from moire.compose import apply_clip_rule
    scaled = Idea("scaled", lambda cfa: apply_clip_rule(cfa, pixel_local(cfa) * 1.1), home=("colour_edges",),
                  bar=lambda r: (True, ""), changes_tone=True)
    assert ladder.t0(scaled)["pass"]
    lumpy = Idea("lumpy", lambda cfa: pixel_local(cfa) * (1 + 0.1 * (np.arange(cfa.v.shape[1]) > 30)),
                 home=("colour_edges",), bar=lambda r: (True, ""), changes_tone=True)
    assert not ladder.t0(lumpy)["pass"]


def test_summary_names_reference_base(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    idea = Idea("ref", lambda cfa, base="rust_pixel_edge": rust_modes([cfa])[0][base], home=("colour_edges",),
                bar=lambda r: (True, ""))
    r = ladder.t1(idea, {"base": "rust_pixel_edge"}, home_only=True, quiet=True)
    assert r["results"]["colour_edges"]["ref_base"] == "rust_pixel_edge"


def test_tone_changing_idea_judged_on_spectral_truth_only():
    from moire.spectral.scenes import SPECTRAL_SCENES
    tone = Idea("t", lambda cfa: cfa.v, home=("patch_chart",), bar=lambda r: (True, ""), changes_tone=True)
    plain = Idea("p", lambda cfa: cfa.v, home=("patch_chart",), bar=lambda r: (True, ""))
    assert set(ladder._judged(tone, ["colour_edges", "patch_chart", "s_red_light"])) == {"patch_chart", "s_red_light"}
    assert ladder._judged(plain, ["colour_edges", "patch_chart"]) == ["colour_edges", "patch_chart"]
    assert "s_colour_edges" in SPECTRAL_SCENES and "colour_edges" not in SPECTRAL_SCENES
