"""Tuning sets module globals; the registered methods must read them."""
import numpy as np
from moire import dehum, variational
from moire.registry import METHODS
from moire.scenes import SCENES, mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])


def _cfa():
    return mosaic(SCENES["zoneplate_colour"](0)[200:296, 200:296], RGGB, NEUTRAL, np.ones(3), None, 0)[0]


def test_dehum_reads_fallback_var_at_call_time(monkeypatch):
    cfa = _cfa()
    a = METHODS["D_dehum"](cfa)
    monkeypatch.setattr(dehum, "FALLBACK_VAR", 1e9)
    b = METHODS["D_dehum"](cfa)
    assert np.abs(a - b).max() > 1e-3


def test_variational_reads_weights_at_call_time(monkeypatch):
    cfa = _cfa()
    monkeypatch.setattr(variational, "LAM_TV", 1e-3)
    a = variational.variational_method(cfa, iters=20)
    monkeypatch.setattr(variational, "LAM_TV", 1e-1)
    b = variational.variational_method(cfa, iters=20)
    assert np.abs(a - b).max() > 1e-4
