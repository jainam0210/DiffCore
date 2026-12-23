"""Module system: Module, Parameter, Sequential, ModuleList (D15)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from diffcore.tensor import Tensor

if TYPE_CHECKING:
    from os import PathLike

__all__ = ["Parameter", "Module", "Sequential", "ModuleList"]


class Parameter(Tensor):
    """A leaf Tensor that always requires grad and is registered by :class:`Module` when
    assigned as an attribute (torch ``nn.Parameter``). Must be floating."""

    __slots__ = ()

    def __init__(self, data: Any) -> None:
        # Copies ``data`` (D5 dtype rules); a non-floating dtype raises TypeError.
        super().__init__(data, requires_grad=True)

    def __repr__(self) -> str:
        return "Parameter containing:\n" + super().__repr__()


class Module:
    """Base class of all layers and models (torch ``nn.Module``, D15).

    Assigning a :class:`Parameter` attribute registers it in ``_parameters``, a Module in
    ``_modules``; ``register_buffer`` adds non-trainable ndarray state. Plain Tensors are not
    registered. Subclasses call ``super().__init__()`` and implement ``forward``.
    """

    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_buffers", {})

    # ----------------------------------------------------------------- attributes
    def _registries(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        d = self.__dict__
        if "_parameters" not in d:
            raise AttributeError(
                f"cannot assign attributes to {type(self).__name__} before Module.__init__() "
                "has run; call super().__init__() first"
            )
        return d["_parameters"], d["_modules"], d["_buffers"]

    def __setattr__(self, name: str, value: Any) -> None:
        """Register Parameters, Modules and buffers by attribute assignment (D15)."""
        if isinstance(value, Parameter | Module):
            params, modules, buffers = self._registries()
            self.__dict__.pop(name, None)
            for reg in (params, modules, buffers):
                reg.pop(name, None)
            (params if isinstance(value, Parameter) else modules)[name] = value
            return
        d = self.__dict__
        buffers = d.get("_buffers")
        if buffers is not None and name in buffers:
            if value is not None and not isinstance(value, np.ndarray):
                raise TypeError(
                    f"cannot assign {type(value).__name__} to buffer {name!r} "
                    "(an np.ndarray or None is required)"
                )
            buffers[name] = value
            return
        for reg_name in ("_parameters", "_modules"):
            reg = d.get(reg_name)
            if reg is not None:
                reg.pop(name, None)
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        # Only called when normal lookup fails: look in the registries.
        d = self.__dict__
        for reg_name in ("_parameters", "_modules", "_buffers"):
            reg = d.get(reg_name)
            if reg is not None and name in reg:
                return reg[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        d = self.__dict__
        for reg_name in ("_parameters", "_modules", "_buffers"):
            reg = d.get(reg_name)
            if reg is not None and name in reg:
                del reg[name]
                return
        object.__delattr__(self, name)

    # ----------------------------------------------------------------- calling
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the module's output. Subclasses must override."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call ``forward`` (torch ``Module.__call__``; no hooks)."""
        return self.forward(*args, **kwargs)

    # ----------------------------------------------------------------- registration
    def register_buffer(self, name: str, tensor: np.ndarray | None) -> None:
        """Register non-trainable state (e.g. running stats) included in ``state_dict``."""
        params, modules, buffers = self._registries()
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"buffer name must be a non-empty string without '.', got {name!r}")
        if tensor is not None and not isinstance(tensor, np.ndarray):
            raise TypeError(
                f"buffer {name!r} must be an np.ndarray or None, got {type(tensor).__name__}"
            )
        if name in params or name in modules or (name in self.__dict__ and name not in buffers):
            raise KeyError(f"attribute {name!r} already exists")
        buffers[name] = tensor

    # ----------------------------------------------------------------- traversal
    def _named_modules(self, prefix: str = "") -> Iterator[tuple[str, Module]]:
        """``(dotted_prefix, module)`` for this module and descendants, each module once."""
        seen: set[int] = set()
        stack: list[tuple[str, Module]] = [(prefix, self)]
        while stack:
            name, mod = stack.pop()
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            yield name, mod
            children = [
                (f"{name}.{child_name}" if name else child_name, child)
                for child_name, child in mod._modules.items()
            ]
            stack.extend(reversed(children))  # depth first, registration order

    def _named_members(
        self, registry: str, prefix: str, dedupe: bool, all_paths: bool = False
    ) -> Iterator[tuple[str, Any]]:
        """Members of ``registry`` with dotted names. With ``all_paths`` a module reachable by
        several paths contributes under every path (state_dict, like torch)."""
        seen: set[int] = set()
        walk = self._all_paths(prefix) if all_paths else self._named_modules(prefix)
        for mod_name, mod in walk:
            for name, value in getattr(mod, registry).items():
                if value is None:
                    continue
                if dedupe:
                    if id(value) in seen:
                        continue
                    seen.add(id(value))
                yield (f"{mod_name}.{name}" if mod_name else name), value

    def _all_paths(self, prefix: str) -> Iterator[tuple[str, Module]]:
        stack: list[tuple[str, Module, tuple[int, ...]]] = [(prefix, self, ())]
        while stack:
            name, mod, ancestors = stack.pop()
            yield name, mod
            path = (*ancestors, id(mod))
            children = [
                (f"{name}.{child_name}" if name else child_name, child, path)
                for child_name, child in mod._modules.items()
                if id(child) not in path  # guard against cycles
            ]
            stack.extend(reversed(children))

    def parameters(self) -> Iterator[Parameter]:
        """All parameters, recursively, each shared parameter once (identity de-duplication)."""
        for _, p in self.named_parameters():
            yield p

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        """``(dotted_name, parameter)`` pairs, recursively, de-duplicated by identity."""
        yield from self._named_members("_parameters", prefix, dedupe=True)

    def buffers(self) -> Iterator[np.ndarray]:
        """All buffers, recursively."""
        for _, b in self.named_buffers():
            yield b

    def named_buffers(self, prefix: str = "") -> Iterator[tuple[str, np.ndarray]]:
        """``(dotted_name, buffer)`` pairs, recursively."""
        yield from self._named_members("_buffers", prefix, dedupe=True)

    def children(self) -> Iterator[Module]:
        """Immediate submodules in registration order."""
        seen: set[int] = set()
        for child in self._modules.values():
            if id(child) not in seen:
                seen.add(id(child))
                yield child

    def modules(self) -> Iterator[Module]:
        """This module and all descendants, depth first, each once."""
        for _, mod in self._named_modules():
            yield mod

    # ----------------------------------------------------------------- modes and grads
    def train(self, mode: bool = True) -> Module:
        """Set ``training`` on this module and all descendants; returns self (torch)."""
        for mod in self.modules():
            object.__setattr__(mod, "training", bool(mode))
        return self

    def eval(self) -> Module:
        """``train(False)``. Does not disable grad recording (torch semantics, D11)."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Set every parameter's ``grad`` to None (torch default ``set_to_none=True``)."""
        for p in self.parameters():
            p.grad = None

    def num_parameters(self) -> int:
        """Total number of scalar parameters (shared parameters counted once)."""
        return sum(p.size for p in self.parameters())

    # ----------------------------------------------------------------- state
    def state_dict(self) -> dict[str, np.ndarray]:
        """Parameters and buffers as NumPy copies keyed by dotted names (torch). A parameter
        reachable by several paths appears under each of them, as in torch."""
        out: dict[str, np.ndarray] = {}
        for name, p in self._named_members("_parameters", "", dedupe=False, all_paths=True):
            out[name] = p.data.copy()
        for name, b in self._named_members("_buffers", "", dedupe=False, all_paths=True):
            out[name] = b.copy()
        return out

    def load_state_dict(
        self, state_dict: dict[str, Any], strict: bool = True
    ) -> tuple[list[str], list[str]]:
        """Copy arrays into parameters and buffers. Missing keys, unexpected keys, shape and
        dtype mismatches are all reported in one error; with ``strict=False`` only key mismatches
        are tolerated (D24). Returns ``(missing_keys, unexpected_keys)`` (D46, torch), both empty
        after a successful strict load.

        Raises ``RuntimeError`` (torch). Values may be ndarrays or Tensors; dtypes are never
        cast silently. Data is copied in place, so parameter identities (and optimizers holding
        them) stay valid.
        """
        targets: dict[str, np.ndarray] = {}
        params = dict(self._named_members("_parameters", "", dedupe=False, all_paths=True))
        for name, p in params.items():
            targets[name] = p.data
        for name, b in self._named_members("_buffers", "", dedupe=False, all_paths=True):
            targets[name] = b
        missing = [k for k in targets if k not in state_dict]
        unexpected = [k for k in state_dict if k not in targets]
        problems: list[str] = []
        if strict and missing:
            problems.append("Missing key(s): " + ", ".join(repr(k) for k in missing))
        if strict and unexpected:
            problems.append("Unexpected key(s): " + ", ".join(repr(k) for k in unexpected))
        sources: dict[str, np.ndarray] = {}
        for key, target in targets.items():
            if key not in state_dict:
                continue
            value = state_dict[key]
            arr = value.data if isinstance(value, Tensor) else value
            if not isinstance(arr, np.ndarray):
                problems.append(
                    f"value for {key!r} must be an np.ndarray or Tensor, got {type(value).__name__}"
                )
                continue
            if arr.shape != target.shape:
                problems.append(
                    f"size mismatch for {key!r}: checkpoint shape {arr.shape}, "
                    f"model shape {target.shape}"
                )
            elif arr.dtype != target.dtype:
                problems.append(
                    f"dtype mismatch for {key!r}: checkpoint dtype {arr.dtype}, "
                    f"model dtype {target.dtype}"
                )
            else:
                sources[key] = arr
        if problems:
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}:\n\t"
                + "\n\t".join(problems)
            )
        for key, arr in sources.items():
            targets[key][...] = arr
            if key in params:  # buffers are plain ndarrays, which graphs snapshot (D82)
                params[key]._bump_version()
        return missing, unexpected

    def save(self, path: str | PathLike[str]) -> None:
        """Write ``state_dict()`` to an ``.npz`` file with ``diffcore.save`` (D24)."""
        from diffcore import serialization

        serialization.save(self.state_dict(), path, kind="module")

    def load(self, path: str | PathLike[str], strict: bool = True) -> None:
        """Load a file written by :meth:`save` via ``load_state_dict`` (D24). A file of another
        kind (e.g. an optimizer checkpoint) raises ``ValueError``."""
        from diffcore import serialization

        state, meta = serialization._load(path)
        if meta["kind"] != "module":
            raise ValueError(
                f"{path!s} holds a {meta['kind']!r} checkpoint, not a module state_dict"
            )
        self.load_state_dict(state, strict=strict)

    # ----------------------------------------------------------------- repr
    def _extra_repr(self) -> str:
        """One-line description inside the parentheses; subclasses override."""
        return ""

    def __repr__(self) -> str:
        """Indented tree of submodules, like torch."""
        extra = self._extra_repr()
        if not self._modules:
            return f"{type(self).__name__}({extra})"
        lines = [extra] if extra else []
        for name, child in self._modules.items():
            child_repr = repr(child).replace("\n", "\n  ")
            lines.append(f"({name}): {child_repr}")
        body = "\n  ".join(lines)
        return f"{type(self).__name__}(\n  {body}\n)"


class Sequential(Module):
    """Chain of modules applied in order; indexable and sized (torch ``nn.Sequential``)."""

    def __init__(self, *modules: Module) -> None:
        super().__init__()
        for i, m in enumerate(modules):
            if not isinstance(m, Module):
                raise TypeError(f"Sequential argument {i} is {type(m).__name__}, not a Module")
            self._modules[str(i)] = m

    def forward(self, x: Any) -> Any:
        """Feed ``x`` through every module in order."""
        for m in self._modules.values():
            x = m(x)
        return x

    def __getitem__(self, index: int | slice) -> Module:
        """The module at ``index`` (a slice returns a new Sequential)."""
        mods = list(self._modules.values())
        if isinstance(index, slice):
            return Sequential(*mods[index])
        return mods[index]

    def __len__(self) -> int:
        """Number of modules."""
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        """Iterate over the modules in order."""
        return iter(list(self._modules.values()))


class ModuleList(Module):
    """List of registered submodules without a ``forward`` (torch ``nn.ModuleList``)."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        super().__init__()
        for m in modules or ():
            self.append(m)

    def append(self, module: Module) -> ModuleList:
        """Append and register ``module``; returns self."""
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList.append expects a Module, got {type(module).__name__}")
        self._modules[str(len(self._modules))] = module
        return self

    def __getitem__(self, index: int) -> Module:
        """The module at ``index``."""
        return list(self._modules.values())[index]

    def __len__(self) -> int:
        """Number of modules."""
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        """Iterate over the modules in order."""
        return iter(list(self._modules.values()))
