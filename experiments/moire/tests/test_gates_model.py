"""The object-colour solid and the light estimate behind gates 4a and 4b."""
import numpy as np

from moire.spectral import sensor, solid


def test_hull_contains_greys_and_excludes_impossible():
    h = solid.hull(sensor.LIGHTS["d65"])
    n = sensor.neutral(sensor.LIGHTS["d65"]); grey = n / n.sum()
    assert h.find_simplex(grey[:2]) >= 0
    assert h.find_simplex(np.array([0.98, 0.01])) < 0   # pure red past the dye's reach


def test_light_from_neutral_round_trip():
    assert solid.light_from_neutral(sensor.neutral(sensor.blackbody(3000))) in ("bb2750", "bb3000", "bb3250")
    assert solid.light_from_neutral(sensor.neutral(sensor.LIGHTS["sodium"])) == "sodium"


def test_light_spectrum_by_key():
    np.testing.assert_allclose(solid.light_spectrum("bb6500"), sensor.blackbody(6500))
