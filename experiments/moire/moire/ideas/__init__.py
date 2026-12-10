"""Ideas under test. Each module registers an Idea on import; load_all()
imports every module in this package."""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Idea:
    name: str
    method: Callable[..., np.ndarray]          # method(cfa, **params)
    home: tuple[str, ...]                      # case names where it should win
    bar: Callable[[dict], tuple[bool, str]]    # per-scene results -> (pass, reason)
    base: str = "rust_pixel_local"
    extra: tuple[str, ...] = ()                # metric names, "name" or "name:mask"
    real: bool = True
    real_bar: Callable[[dict], tuple[bool, str]] | None = None
    sentinels: tuple[str, ...] | None = None   # None: the ladder's default set
    changes_tone: bool = False                 # T0 checks flat colour is flat, not equal-weight
    hdr_clip: bool = False                     # T0 checks hdr_clip_rule instead of merge4 clip_rule


REGISTRY: dict[str, Idea] = {}


def register(idea: Idea) -> Idea:
    REGISTRY[idea.name] = idea
    return idea


def load_all() -> dict[str, Idea]:
    for m in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{m.name}")
    return REGISTRY
