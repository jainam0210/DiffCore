"""Safe ``.npz`` + JSON-metadata persistence of state dicts (D24). No pickle anywhere."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any

__all__ = ["FORMAT_VERSION", "save", "load"]

#: Bumped whenever the on-disk layout changes (D24).
FORMAT_VERSION = 1


def save(state_dict: Mapping[str, Any], path: str | PathLike[str], *, kind: str = "module") -> None:
    """Write an uncompressed ``.npz`` with one array per dotted name plus ``__diffcore_meta__``:
    a uint8 array of UTF-8 JSON ``{format_version, diffcore_version, dtypes, shapes, kind}``
    where ``kind`` is ``'module'`` or ``'optimizer'`` (D24; the analogue of ``torch.save`` for
    state dicts only)."""
    raise NotImplementedError("save: implemented in step 2/3")


def load(path: str | PathLike[str]) -> dict[str, Any]:
    """Read a file written by :func:`save` with ``np.load(allow_pickle=False)``, validate the
    metadata (format version, dtypes, shapes) and return the state dict. Corrupt or foreign
    files raise ``ValueError`` with a useful message (D24)."""
    raise NotImplementedError("load: implemented in step 2/3")
