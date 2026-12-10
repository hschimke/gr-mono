"""Run a function under a wall-clock limit, in a forked child process.

Past the limit the child is terminated and joined, so nothing keeps
running, and the caller records a failure."""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
import traceback
from typing import Callable, TypeVar

T = TypeVar("T")
_CTX = mp.get_context("fork")


def _child(fn, conn) -> None:
    os.setpgrp()   # own process group, so a timeout also stops what fn started
    try:
        conn.send(("ok", fn()))
    except BaseException as e:  # noqa: BLE001 - reported to the parent
        conn.send(("err", (e, traceback.format_exc())))
    finally:
        conn.close()


def run(fn: Callable[[], T], seconds: float) -> tuple[T | None, float, bool]:
    """(result, elapsed seconds, timed_out). Errors in fn are re-raised."""
    parent, child = _CTX.Pipe(duplex=False)
    p = _CTX.Process(target=_child, args=(fn, child), daemon=True)
    t0 = time.time()
    p.start()
    child.close()
    ready = parent.poll(seconds)
    if not ready:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        p.join(2)
        if p.is_alive():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.join()
        return None, time.time() - t0, True
    try:
        kind, value = parent.recv()
    except EOFError:
        p.join()
        raise RuntimeError(f"budget child died with exit code {p.exitcode}")
    p.join()
    dt = time.time() - t0
    if kind == "err":
        e, tb = value
        raise e from RuntimeError(tb)
    return value, dt, False
