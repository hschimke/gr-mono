"""The five Review Focus invariants, for every registered method. The checks
live in moire.invariants so the ladder's T0 runs the same ones."""
import pytest

from moire import invariants
from moire.registry import METHODS

GRIDDY = {"pixel"}  # pixel mode keeps the filter grid by design
# Recursive filters put their diffuse prior at one end of each line, so a
# mirror differs at the ~1e-5 level near the frame edge (numerics only).
MIRROR_TOL = {"D_dehum": 2e-5}


@pytest.mark.parametrize("name", METHODS)
def test_invariants_all_methods(name):
    res = invariants.check(METHODS[name], griddy=name in GRIDDY, mirror_tol=MIRROR_TOL.get(name, 1e-6))
    assert {k: v for k, v in res.items() if v} == {}
