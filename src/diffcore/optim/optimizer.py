"""Optimizer base class (D20)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from diffcore.tensor import Tensor

__all__ = ["Optimizer"]


class Optimizer:
    """Base optimizer holding ``param_groups`` (a list of dicts with ``params`` and
    hyperparameters, so schedulers can change ``lr``) and per-parameter ``state`` (torch
    ``optim.Optimizer``, D20). Parameters whose ``grad`` is None are skipped by ``step``;
    updates modify ``param.data`` in place outside the graph (D13).

    ``state`` is keyed by the parameter's index in the concatenation of all groups' ``params``
    (the same indices ``state_dict`` uses), not by the parameter object as in torch."""

    param_groups: list[dict[str, Any]]
    state: dict[int, dict[str, Any]]

    def __init__(
        self, params: Iterable[Tensor] | Iterable[dict[str, Any]], defaults: dict[str, Any]
    ) -> None:
        if isinstance(params, Tensor):
            raise TypeError("params must be an iterable of Tensors or dicts, got a single Tensor")
        items = list(params)
        if not items:
            raise ValueError("optimizer got an empty parameter list")
        groups = items if isinstance(items[0], dict) else [{"params": items}]
        self.defaults = dict(defaults)
        self.param_groups = []
        self.state = {}
        seen: set[int] = set()
        for raw in groups:
            if not isinstance(raw, dict):
                raise TypeError("param groups must all be dicts when the first one is a dict")
            group = dict(raw)
            ps = group.get("params")
            ps = [ps] if isinstance(ps, Tensor) else list(ps or [])
            for p in ps:
                if not isinstance(p, Tensor):
                    raise TypeError(f"optimizer can only optimize Tensors, got {type(p).__name__}")
                if not p.is_leaf:
                    raise ValueError("can't optimize a non-leaf Tensor")
                if p.dtype.kind != "f":
                    raise TypeError(f"optimizer can only optimize floating tensors, got {p.dtype}")
                if id(p) in seen:
                    raise ValueError("some parameters appear in more than one parameter group")
                seen.add(id(p))
            group["params"] = ps
            for key, value in self.defaults.items():
                group.setdefault(key, value)
            self.param_groups.append(group)

    def _indexed(self) -> Iterator[tuple[dict[str, Any], int, Tensor]]:
        """``(group, global_index, param)`` for every parameter."""
        i = 0
        for group in self.param_groups:
            for p in group["params"]:
                yield group, i, p
                i += 1

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Reset gradients: to None by default, else to zeros (torch)."""
        for _, _, p in self._indexed():
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad[...] = 0

    def step(self) -> None:
        """Apply one update to every parameter with a gradient."""
        raise NotImplementedError(f"{type(self).__name__} must implement step")

    def state_dict(self) -> dict[str, Any]:
        """``{'state': {param_index: {name: ndarray}}, 'param_groups': [...]}``; arrays only, step
        counts as int64 arrays, parameters referred to by index (D20, D24)."""
        state: dict[int, dict[str, np.ndarray]] = {}
        for idx, entries in self.state.items():
            state[idx] = {
                k: np.array(v, dtype=np.int64) if k == "step" else np.array(v, copy=True)
                for k, v in entries.items()
            }
        groups = []
        start = 0
        for group in self.param_groups:
            saved = {k: v for k, v in group.items() if k != "params"}
            n = len(group["params"])
            saved["params"] = list(range(start, start + n))
            start += n
            groups.append(saved)
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore state saved by :meth:`state_dict` so training resumes exactly (SPEC 3.5).

        Accepts the output of ``state_dict()`` or of ``diffcore.load`` on an optimizer file.
        Group count and sizes, and every state array's shape and dtype, must match this
        optimizer (``ValueError`` otherwise); nothing changes unless all checks pass."""
        try:
            saved_groups = list(state_dict["param_groups"])
            saved_state = dict(state_dict["state"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "optimizer state_dict must have 'state' and 'param_groups' entries"
            ) from exc
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups, optimizer has "
                f"{len(self.param_groups)}"
            )
        params = [p for _, _, p in self._indexed()]
        index_map: dict[int, int] = {}
        new_groups = []
        start = 0
        for j, (group, saved) in enumerate(zip(self.param_groups, saved_groups, strict=True)):
            saved_ids = [int(i) for i in np.asarray(saved["params"]).ravel()]
            n = len(group["params"])
            if len(saved_ids) != n:
                raise ValueError(
                    f"loaded parameter group {j} has {len(saved_ids)} parameters, optimizer "
                    f"group has {n}"
                )
            index_map.update(zip(saved_ids, range(start, start + n), strict=True))
            start += n
            restored = {k: _restore(group.get(k), v) for k, v in saved.items() if k != "params"}
            new_groups.append({**group, **restored, "params": group["params"]})
        new_state: dict[int, dict[str, Any]] = {}
        for key, entries in saved_state.items():
            if int(key) not in index_map:
                raise ValueError(f"loaded state refers to unknown parameter index {key}")
            idx = index_map[int(key)]
            p = params[idx]
            restored_entries: dict[str, Any] = {}
            for name, value in entries.items():
                arr = np.asarray(value)
                if name == "step":
                    restored_entries[name] = int(arr)
                    continue
                if arr.shape != p.shape or arr.dtype != p.dtype:
                    raise ValueError(
                        f"state {name!r} of parameter {idx} has shape {arr.shape} and dtype "
                        f"{arr.dtype}, parameter has shape {p.shape} and dtype {p.dtype}"
                    )
                restored_entries[name] = arr.copy()
            new_state[idx] = restored_entries
        self.param_groups = new_groups
        self.state = new_state


def _restore(current: Any, value: Any) -> Any:
    """Convert a saved hyperparameter (possibly a 0-d or 1-d array after a file round trip) back
    to the Python type the optimizer uses."""
    if isinstance(current, bool):
        return bool(np.asarray(value))
    if isinstance(current, tuple):
        return tuple(np.asarray(value).tolist())
    if isinstance(current, int):
        return int(np.asarray(value))
    if isinstance(current, float):
        return float(np.asarray(value))
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else tuple(value.tolist())
    return value
