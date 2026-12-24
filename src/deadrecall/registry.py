"""Plug-in registry. A new idea is a new file: no existing file needs editing.

    @register("decoder", "D0")
    class Top1: ...

    build("decoder", {"name": "D0", "sigma": 1.5})
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from typing import Any

AXES = {
    "world": "deadrecall.world",
    "proprio": "deadrecall.world",
    "key": "deadrecall.memory",
    "index": "deadrecall.memory",
    "update": "deadrecall.memory",
    "memory": "deadrecall.memory",
    "appearance": "deadrecall.estimation",
    "decoder": "deadrecall.estimation",
    "fusion": "deadrecall.estimation",
    "wildcard": "deadrecall.arena",
}
_PLUGINS: dict[tuple[str, str], Callable[..., Any]] = {}


def register(axis: str, name: str):
    if axis not in AXES:
        raise KeyError(f"unknown axis {axis!r}; choose from {sorted(AXES)}")

    def wrap(factory):
        old = _PLUGINS.get((axis, name))
        if old is not None and _identity(old) != _identity(factory):
            raise KeyError(f"{axis}/{name} is already registered by {old!r}")
        _PLUGINS[axis, name] = factory
        return factory

    return wrap


def _identity(factory) -> tuple[str, str]:
    """Same module and name: a reload of the same plug-in, not a clash."""
    return factory.__module__, factory.__qualname__


def _discover(axis: str) -> None:
    package = importlib.import_module(AXES[axis])
    for module in pkgutil.iter_modules(package.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{package.__name__}.{module.name}")


def available(axis: str) -> list[str]:
    _discover(axis)
    return sorted(n for a, n in _PLUGINS if a == axis)


def build(axis: str, spec: dict[str, Any] | str, **extra: Any) -> Any:
    """Build a plug-in from a config entry: a name, or a dict with ``name`` and parameters."""
    params = {"name": spec} if isinstance(spec, str) else dict(spec)
    name = params.pop("name")
    if (axis, name) not in _PLUGINS:
        _discover(axis)
    if (axis, name) not in _PLUGINS:
        raise KeyError(f"no {axis} called {name!r}; available: {available(axis)}")
    return _PLUGINS[axis, name](**params, **extra)
