"""Optimizer base class (D20)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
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

    #: State entries of a built-in algorithm; None means load_state_dict cannot check them.
    _state_names: tuple[str, ...] | None = None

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
            elif isinstance(p.grad, np.ndarray):
                p.grad[...] = 0
            else:  # a NumPy scalar, which arithmetic on 0-d arrays produces (D91)
                p.grad = np.zeros_like(p.data)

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
        Group count and sizes, the hyperparameter names, the state entries and every state
        array's shape and dtype must match this optimizer (``ValueError`` otherwise); nothing
        changes unless all checks pass. Hyperparameters are restored by meaning (rates as floats,
        flags as bools, betas as two floats), whatever this optimizer was constructed with. A
        parameter that never received a gradient has no state (D92)."""
        saved = _check_state_dict(state_dict)
        saved_groups = saved["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups, optimizer has "
                f"{len(self.param_groups)}"
            )
        params = [p for _, _, p in self._indexed()]
        index_map: dict[int, int] = {}
        new_groups = []
        start = 0
        for j, (group, new) in enumerate(zip(self.param_groups, saved_groups, strict=True)):
            n = len(group["params"])
            if len(new["params"]) != n:
                raise ValueError(
                    f"loaded parameter group {j} has {len(new['params'])} parameters, optimizer "
                    f"group has {n}"
                )
            missing = [k for k in self.defaults if k not in new]
            if missing:
                raise ValueError(f"loaded parameter group {j} lacks {missing}")
            index_map.update(zip(new["params"], range(start, start + n), strict=True))
            start += n
            new_groups.append({**group, **new, "params": group["params"]})
        names = vars(type(self)).get("_state_names")  # not inherited: a subclass may differ
        new_state: dict[int, dict[str, Any]] = {}
        for key, entries in saved["state"].items():
            idx = index_map[key]
            if names is not None:
                _check_complete(idx, entries, names)
            p = params[idx]
            restored: dict[str, Any] = {}
            for name, arr in entries.items():
                if name == "step":
                    restored[name] = int(arr)
                    continue
                if arr.shape != p.shape or arr.dtype != p.dtype:
                    raise ValueError(
                        f"state {name!r} of parameter {idx} has shape {arr.shape} and dtype "
                        f"{arr.dtype}, parameter has shape {p.shape} and dtype {p.dtype}"
                    )
                restored[name] = arr.copy()
            if restored:
                new_state[idx] = restored
        self.param_groups = new_groups
        self.state = new_state


# --------------------------------------------------------------------------- state dict format
# The type of a hyperparameter follows from its name, never from the value a constructor happened
# to get: ``lr=0`` as a placeholder must not turn a restored 0.125 into an int (D92).
_RATES = frozenset({"lr", "momentum", "dampening", "weight_decay", "eps", "initial_lr"})
_FLAGS = frozenset({"nesterov"})
_PAIRS = frozenset({"betas"})

# (hyperparameters, state entries) of the built-in algorithms. A checkpoint does not name its
# algorithm, so without an optimizer at hand it is recognised by its hyperparameters.
_SGD_STATE = ("momentum_buffer",)
_ADAM_STATE = ("step", "exp_avg", "exp_avg_sq")
_ALGORITHMS = (
    (frozenset({"lr", "momentum", "dampening", "weight_decay", "nesterov"}), _SGD_STATE),
    (frozenset({"lr", "betas", "eps", "weight_decay"}), _ADAM_STATE),
)


def _check_state_dict(state_dict: Any) -> dict[str, Any]:
    """Validate the structure of an optimizer state dict and return it in canonical form: int
    indices, ndarray state, Python hyperparameters typed by name. Raises ``ValueError``.

    It needs no optimizer, so ``diffcore.save`` and ``diffcore.load`` use it too. Entries of a
    built-in algorithm must be complete; those of an unknown one get the generic checks only."""
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"optimizer state_dict must be a mapping, got {type(state_dict).__name__}")
    for key in state_dict:
        if key not in ("state", "param_groups"):
            raise ValueError(f"unexpected entry {key!r} in an optimizer checkpoint")
    saved_state, saved_groups = state_dict.get("state"), state_dict.get("param_groups")
    if (
        not isinstance(saved_state, Mapping)
        or not isinstance(saved_groups, list | tuple)
        or not saved_groups
    ):
        raise ValueError(
            "optimizer state_dict must have 'state' and 'param_groups' entries: a mapping and a "
            "list with at least one group"
        )
    groups = []
    expected: dict[int, tuple[str, ...] | None] = {}  # parameter index -> its state entries
    for j, saved in enumerate(saved_groups):
        if not isinstance(saved, Mapping):
            raise ValueError(f"parameter group {j} must be a mapping, got {type(saved).__name__}")
        group = {k: _hyperparameter(j, k, v) for k, v in saved.items() if k != "params"}
        names = next((n for keys, n in _ALGORITHMS if group.keys() - {"initial_lr"} == keys), None)
        group["params"] = _param_indices(j, saved)
        for i in group["params"]:
            if i in expected:
                raise ValueError(f"parameter index {i} is listed more than once in param_groups")
            expected[i] = names
        groups.append(group)
    state: dict[int, dict[str, np.ndarray]] = {}
    for key, entries in saved_state.items():
        idx = _index(key)
        if idx in state:
            raise ValueError(f"the state of parameter {idx} is listed twice")
        if idx not in expected:
            raise ValueError(f"loaded state refers to unknown parameter index {key}")
        if not isinstance(entries, Mapping):
            raise ValueError(
                f"the state of parameter {idx} must be a mapping, got {type(entries).__name__}"
            )
        arrays = {k: np.asarray(v.data if isinstance(v, Tensor) else v) for k, v in entries.items()}
        if "step" in arrays:
            step = arrays["step"]
            if step.dtype != np.int64 or step.ndim != 0:
                raise ValueError(
                    f"state 'step' of parameter {idx} must be an int64 scalar, got dtype "
                    f"{step.dtype} and shape {step.shape}"
                )
            if step < 0:
                raise ValueError(f"state 'step' of parameter {idx} is negative: {step}")
        names = expected[idx]
        if names is not None and arrays.keys() <= set(names):  # other names: a custom algorithm
            _check_complete(idx, arrays, names)
        state[idx] = arrays
    return {"state": state, "param_groups": groups}


def _check_complete(idx: int, entries: Mapping[str, Any], names: tuple[str, ...]) -> None:
    """A parameter that never received a gradient has no entries; otherwise all are needed."""
    if not entries:
        return
    missing = [n for n in names if n not in entries]
    if missing:
        raise ValueError(f"the state of parameter {idx} lacks {missing} (needs {list(names)})")
    extra = [n for n in entries if n not in names]
    if extra:
        raise ValueError(f"the state of parameter {idx} has unexpected {extra}")


def _index(key: Any) -> int:
    """A parameter or group index: a non-negative int, or its canonical decimal string."""
    if isinstance(key, int | np.integer) and not isinstance(key, bool) and key >= 0:
        return int(key)
    if isinstance(key, str) and key.isascii() and key.isdigit() and str(int(key)) == key:
        return int(key)
    raise ValueError(f"invalid index {key!r} in an optimizer checkpoint")


def _param_indices(j: int, group: Mapping[str, Any]) -> list[int]:
    if "params" not in group:
        raise ValueError(f"parameter group {j} has no 'params' entry")
    ids = np.asarray(group["params"])
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError(f"'params' of parameter group {j} must be a list of integers")
    if ids.size and ids.min() < 0:
        raise ValueError(f"'params' of parameter group {j} must hold non-negative indices")
    return [int(i) for i in ids]


def _hyperparameter(j: int, name: str, value: Any) -> Any:
    """``value`` as the Python type its name calls for. After a file round trip it is a 0-d or
    1-d array. A name this module does not know keeps the type it was saved with."""
    if name in _RATES or name in _FLAGS or name in _PAIRS:
        arr = np.asarray(value)
        if name in _RATES and arr.ndim == 0 and arr.dtype.kind in "fiu":
            return float(arr)
        if name in _FLAGS and arr.ndim == 0 and arr.dtype.kind in "biu" and arr in (0, 1):
            return bool(arr)
        if name in _PAIRS and arr.shape == (2,) and arr.dtype.kind in "fiu":
            return (float(arr[0]), float(arr[1]))
        want = "a real scalar" if name in _RATES else "a boolean"
        want = "a pair of real numbers" if name in _PAIRS else want
        raise ValueError(f"{name!r} of parameter group {j} must be {want}, got {value!r}")
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else tuple(value.tolist())
    return tuple(value) if isinstance(value, list) else value
