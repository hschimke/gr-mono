"""Mosaics and baselines are computed once and keyed by the package source."""
import numpy as np

from moire import cache, cases


def test_cached_calls_fn_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    calls = []
    f = lambda: calls.append(1) or np.arange(3)
    cache.cached(("x",), f)
    np.testing.assert_array_equal(cache.cached(("x",), f), np.arange(3))
    assert len(calls) == 1


def test_cache_key_covers_package(monkeypatch):
    h1 = cache.package_hash()
    monkeypatch.setattr(cache, "_extra_bytes", lambda: b"cfa.py edited")
    assert cache.package_hash() != h1


def test_package_hash_reads_shared_modules():
    names = {p.name for p in cache.hashed_files()}
    assert {"cfa.py", "diffusion.py", "baselines.py"} <= names
    assert not any(p.parent.name in ("ideas", "gates") for p in cache.hashed_files())


def test_case_crop_and_baselines(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    c = cases.case("colour_edges", 0, None, 128)
    assert c.cfa.v.shape == (128, 128) and c.truth.shape == (128, 128)
    cases.warm(["colour_edges"], [0], [None], 128)
    for b in cases.BASELINES:
        assert cases.baseline(b, "colour_edges", 0, None, 128).shape == (128, 128)


def test_python_baseline_leaves_module_settings_alone(tmp_path, monkeypatch):
    from params import MODULES
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    snap = lambda: {(m.__name__, k): v for m in set(MODULES.values()) for k, v in vars(m).items() if k.isupper()}
    before = snap()
    cases.baseline("B_diffusion", "colour_edges", 0, None, 64)
    assert snap() == before
