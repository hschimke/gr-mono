"""Wall-clock budgets: a run past its limit is stopped and reported."""
import multiprocessing
import time

from moire import budget


def test_budget_returns_result():
    r, dt, to = budget.run(lambda: 41 + 1, 5)
    assert (r, to) == (42, False)


def test_budget_timeout_kills_and_records():
    before = set(multiprocessing.active_children())
    r, dt, to = budget.run(lambda: time.sleep(30), 0.5)
    assert to and r is None and dt < 3
    assert set(multiprocessing.active_children()) == before


def test_budget_reraises_errors():
    import pytest
    with pytest.raises(RuntimeError, match="boom"):
        budget.run(lambda: (_ for _ in ()).throw(RuntimeError("boom")), 5)
