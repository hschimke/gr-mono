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


def test_budget_timeout_kills_grandchild(tmp_path):
    # A run that started a subprocess (as rust_modes does) must not leave
    # it running after the timeout.
    import os
    import subprocess
    pidfile = tmp_path / "pid"

    def work():
        p = subprocess.Popen(["sleep", "30"])
        pidfile.write_text(str(p.pid))
        p.wait()

    budget.run(work, 1.0)
    pid = int(pidfile.read_text())
    time.sleep(0.3)
    try:
        os.kill(pid, 0)
        alive = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        assert alive.startswith("Z") or alive == "", f"grandchild {pid} still running ({alive})"
    except ProcessLookupError:
        pass


def test_tier_timeout_writes_one_fail_row(tmp_path, monkeypatch):
    import ladder
    from moire.ideas import Idea
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    monkeypatch.setitem(ladder.BUDGET, "t1", 0.5)
    slow = Idea("slow", lambda cfa: time.sleep(30), home=("colour_edges",), bar=lambda r: (True, ""))
    r = ladder.t1(slow, quiet=True)
    rows = (tmp_path / "l.csv").read_text().strip().splitlines()
    assert not r["pass"] and len(rows) == 1 and ",0," in rows[0] and "timeout" in rows[0]
