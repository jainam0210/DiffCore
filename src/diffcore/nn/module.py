"""Module system: Module, Parameter, Sequential, ModuleList (D15)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from diffcore.tensor import Tensor

if TYPE_CHECKING:
    from os import PathLike

    import numpy as np

__all__ = ["Parameter", "Module", "Sequential", "ModuleList"]


class Parameter(Tensor):
    """A leaf Tensor that always requires grad and is registered by :class:`Module` when
    assigned as an attribute (torch ``nn.Parameter``). Must be floating."""

    def __init__(self, data: Any) -> None:
        raise NotImplementedError("Parameter: implemented in step 2/3")


class Module:
    """Base class of all layers and models (torch ``nn.Module``, D15).

    Assigning a :class:`Parameter` attribute registers it in ``_parameters``, a Module in
    ``_modules``; ``register_buffer`` adds non-trainable ndarray state. Plain Tensors are not
    registered. Subclasses call ``super().__init__()`` and implement ``forward``.
    """

    training: bool

    def __init__(self) -> None:
        raise NotImplementedError("Module: implemented in step 2/3")

    def __setattr__(self, name: str, value: Any) -> None:
        """Register Parameters, Modules and buffers by attribute assignment (D15)."""
        raise NotImplementedError("Module.__setattr__: implemented in step 2/3")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the module's output. Subclasses must override."""
        raise NotImplementedError("Module.forward: implemented in step 2/3")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call ``forward`` (torch ``Module.__call__``; no hooks)."""
        raise NotImplementedError("Module.__call__: implemented in step 2/3")

    def register_buffer(self, name: str, tensor: np.ndarray | None) -> None:
        """Register non-trainable state (e.g. running stats) included in ``state_dict``."""
        raise NotImplementedError("Module.register_buffer: implemented in step 2/3")

    def parameters(self) -> Iterator[Parameter]:
        """All parameters, recursively, each shared parameter once (identity de-duplication)."""
        raise NotImplementedError("Module.parameters: implemented in step 2/3")

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        """``(dotted_name, parameter)`` pairs, recursively, de-duplicated by identity."""
        raise NotImplementedError("Module.named_parameters: implemented in step 2/3")

    def buffers(self) -> Iterator[np.ndarray]:
        """All buffers, recursively."""
        raise NotImplementedError("Module.buffers: implemented in step 2/3")

    def named_buffers(self, prefix: str = "") -> Iterator[tuple[str, np.ndarray]]:
        """``(dotted_name, buffer)`` pairs, recursively."""
        raise NotImplementedError("Module.named_buffers: implemented in step 2/3")

    def children(self) -> Iterator[Module]:
        """Immediate submodules in registration order."""
        raise NotImplementedError("Module.children: implemented in step 2/3")

    def modules(self) -> Iterator[Module]:
        """This module and all descendants, depth first, each once."""
        raise NotImplementedError("Module.modules: implemented in step 2/3")

    def train(self, mode: bool = True) -> Module:
        """Set ``training`` on this module and all descendants; returns self (torch)."""
        raise NotImplementedError("Module.train: implemented in step 2/3")

    def eval(self) -> Module:
        """``train(False)``. Does not disable grad recording (torch semantics, D11)."""
        raise NotImplementedError("Module.eval: implemented in step 2/3")

    def zero_grad(self) -> None:
        """Set every parameter's ``grad`` to None (torch default ``set_to_none=True``)."""
        raise NotImplementedError("Module.zero_grad: implemented in step 2/3")

    def state_dict(self) -> dict[str, np.ndarray]:
        """Parameters and buffers as NumPy copies keyed by dotted names (torch)."""
        raise NotImplementedError("Module.state_dict: implemented in step 2/3")

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> None:
        """Copy arrays into parameters and buffers. Missing keys, unexpected keys, shape and
        dtype mismatches are all reported in one error; with ``strict=False`` only key mismatches
        are tolerated (D24)."""
        raise NotImplementedError("Module.load_state_dict: implemented in step 2/3")

    def num_parameters(self) -> int:
        """Total number of scalar parameters (shared parameters counted once)."""
        raise NotImplementedError("Module.num_parameters: implemented in step 2/3")

    def save(self, path: str | PathLike[str]) -> None:
        """Write ``state_dict()`` to an ``.npz`` file with ``diffcore.save`` (D24)."""
        raise NotImplementedError("Module.save: implemented in step 2/3")

    def load(self, path: str | PathLike[str], strict: bool = True) -> None:
        """Load a file written by :meth:`save` via ``load_state_dict`` (D24)."""
        raise NotImplementedError("Module.load: implemented in step 2/3")

    def __repr__(self) -> str:
        """Indented tree of submodules, like torch."""
        raise NotImplementedError("Module.__repr__: implemented in step 2/3")


class Sequential(Module):
    """Chain of modules applied in order; indexable and sized (torch ``nn.Sequential``)."""

    def __init__(self, *modules: Module) -> None:
        raise NotImplementedError("Sequential: implemented in step 2/3")

    def forward(self, x: Any) -> Any:
        """Feed ``x`` through every module in order."""
        raise NotImplementedError("Sequential.forward: implemented in step 2/3")

    def __getitem__(self, index: int | slice) -> Module:
        """The module at ``index`` (a slice returns a new Sequential)."""
        raise NotImplementedError("Sequential.__getitem__: implemented in step 2/3")

    def __len__(self) -> int:
        """Number of modules."""
        raise NotImplementedError("Sequential.__len__: implemented in step 2/3")

    def __iter__(self) -> Iterator[Module]:
        """Iterate over the modules in order."""
        raise NotImplementedError("Sequential.__iter__: implemented in step 2/3")


class ModuleList(Module):
    """List of registered submodules without a ``forward`` (torch ``nn.ModuleList``)."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        raise NotImplementedError("ModuleList: implemented in step 2/3")

    def append(self, module: Module) -> ModuleList:
        """Append and register ``module``; returns self."""
        raise NotImplementedError("ModuleList.append: implemented in step 2/3")

    def __getitem__(self, index: int) -> Module:
        """The module at ``index``."""
        raise NotImplementedError("ModuleList.__getitem__: implemented in step 2/3")

    def __len__(self) -> int:
        """Number of modules."""
        raise NotImplementedError("ModuleList.__len__: implemented in step 2/3")

    def __iter__(self) -> Iterator[Module]:
        """Iterate over the modules in order."""
        raise NotImplementedError("ModuleList.__iter__: implemented in step 2/3")
