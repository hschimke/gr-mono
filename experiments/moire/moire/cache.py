"""A disk cache for anything deterministic: mosaics, truths, baseline outputs.

Keys include `package_hash()`, a digest of every module in the `moire`
package (except the ideas and gates under test), the tuned parameters and
the `cfa_npy` binary. Editing any shared module, B's settings or the Rust
example therefore invalidates every entry, not only the edited method's."""
from __future__ import annotations

import hashlib
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "cache"
EXCLUDE = ("ideas", "gates")


def hashed_files() -> list[Path]:
    return sorted(p for p in HERE.rglob("*.py") if not set(p.relative_to(HERE).parts[:-1]) & set(EXCLUDE))


def _extra_bytes() -> bytes:
    return b""


@lru_cache(maxsize=1)
def _files_digest(stamp: tuple) -> str:
    h = hashlib.sha1()
    for p in hashed_files():
        h.update(p.name.encode()); h.update(p.read_bytes())
    tuning = HERE.parent / "results" / "tuning.csv"
    if tuning.exists():
        h.update(tuning.read_bytes())
    from .rust import BIN
    if BIN.exists():
        h.update(str(BIN.stat().st_mtime_ns).encode())
    return h.hexdigest()


def package_hash() -> str:
    from .rust import BIN
    stamp = tuple(p.stat().st_mtime_ns for p in hashed_files()) + (BIN.stat().st_mtime_ns if BIN.exists() else 0,)
    return hashlib.sha1((_files_digest(stamp) + _extra_bytes().hex()).encode()).hexdigest()


def cached(key: tuple, fn: Callable[[], Any]) -> Any:
    k = hashlib.sha1(repr((package_hash(), *key)).encode()).hexdigest()
    path = Path(ROOT) / f"{k}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    value = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{id(value)}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return value
