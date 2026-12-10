from __future__ import annotations

from moire import invariants
from moire.ideas.selfboot import selfboot_method


def test_selfboot_invariants():
    fails = {k: v for k, v in invariants.check(selfboot_method).items() if v}
    assert not fails, fails
