"""Safe ``.npz`` + JSON-metadata persistence of state dicts (D24). No pickle anywhere.

Layout: an uncompressed zip with one ``<name>.npy`` member per dotted name, written with
``allow_pickle=False``, plus ``__diffcore_meta__.npy``, a uint8 array of UTF-8 JSON. Nested
optimizer state dicts are flattened to dotted names: ``state.<param index>.<name>`` and
``param_groups.<group index>.<key>``; scalars and tuples become 0-d / 1-d arrays.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from collections.abc import Mapping
from os import PathLike
from typing import Any

import numpy as np

__all__ = ["FORMAT_VERSION", "save", "load"]

#: Bumped whenever the on-disk layout changes (D24).
FORMAT_VERSION = 1

_META = "__diffcore_meta__"
_META_FIELDS = ("format_version", "diffcore_version", "kind", "dtypes", "shapes")  # all required
_KINDS = ("module", "optimizer")


def _flatten(value: Any, prefix: str, out: dict[str, np.ndarray]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, bool) or not isinstance(key, str | int):
                raise TypeError(f"state_dict keys must be strings, got {key!r}")
            key = str(key)
            if not key or "/" in key:
                raise ValueError(f"invalid state_dict key {key!r}")
            _flatten(item, f"{prefix}.{key}" if prefix else key, out)
        return
    if isinstance(value, list):
        if prefix.endswith("params"):  # optimizer group parameter indices
            out[prefix] = np.asarray(value, dtype=np.int64)
            return
        for i, item in enumerate(value):
            _flatten(item, f"{prefix}.{i}" if prefix else str(i), out)
        return
    if hasattr(value, "data") and isinstance(getattr(value, "data", None), np.ndarray):
        value = value.data  # a Tensor
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(
            f"cannot save {prefix!r}: dtype {arr.dtype} is not numeric (no pickle support)"
        )
    out[prefix] = arr


def save(state_dict: Mapping[str, Any], path: str | PathLike[str], *, kind: str = "module") -> None:
    """Write an uncompressed ``.npz`` with one array per dotted name plus ``__diffcore_meta__``:
    a uint8 array of UTF-8 JSON ``{format_version, diffcore_version, dtypes, shapes, kind}``
    where ``kind`` is ``'module'`` or ``'optimizer'`` (D24; the analogue of ``torch.save`` for
    state dicts only).

    The file is written exactly at ``path`` (no suffix is added) through a temporary file that
    is renamed into place, so an interrupted save never leaves a half-written checkpoint. An
    ``'optimizer'`` state dict must have the ``{'state': ..., 'param_groups': [...]}`` layout of
    ``Optimizer.state_dict()`` (D54); anything else raises ``ValueError`` and writes nothing."""
    from diffcore import __version__

    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"state_dict must be a mapping, got {type(state_dict).__name__}")
    arrays: dict[str, np.ndarray] = {}
    _flatten(state_dict, "", arrays)
    if _META in arrays:
        raise ValueError(f"{_META!r} is a reserved name")
    if kind == "optimizer":  # D54 layout; reject here what load() would reject, before writing
        _unflatten_optimizer(arrays)
    meta = {
        "format_version": FORMAT_VERSION,
        "diffcore_version": __version__,
        "kind": kind,
        "dtypes": {k: a.dtype.str for k, a in arrays.items()},
        "shapes": {k: list(a.shape) for k, a in arrays.items()},
    }
    arrays[_META] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".diffcore-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_STORED) as zf:
            for name, arr in arrays.items():
                with zf.open(name + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, arr, allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read(path: str | PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read and validate every array and the metadata; raise ValueError for anything foreign."""
    where = os.fspath(path)
    if not os.path.exists(where):
        raise FileNotFoundError(f"no such checkpoint: {where!r}")
    corrupt = f"{where!r} is not a valid DiffCore checkpoint (corrupt or not an .npz file)"
    try:
        loaded = np.load(where, allow_pickle=False)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{corrupt}: {exc}") from exc
    if not isinstance(loaded, np.lib.npyio.NpzFile):  # a bare .npy file gives an ndarray
        raise ValueError(f"{corrupt}: it holds a single .npy array")
    try:
        with loaded as npz:
            arrays = {name: npz[name] for name in npz.files}
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{corrupt}: {exc}") from exc
    raw = arrays.pop(_META, None)
    if raw is None:
        raise ValueError(f"{where!r} has no {_META} entry: it was not written by diffcore.save")
    try:
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError(f"metadata must be a 1-d uint8 array, got {raw.dtype} {raw.shape}")
        meta = json.loads(raw.tobytes().decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("metadata is not a JSON object")
        absent = [field for field in _META_FIELDS if field not in meta]
        if absent:
            raise ValueError(f"missing metadata field(s) {absent}")
        version = meta["format_version"]
        kind = meta["kind"]
        dtypes, shapes = dict(meta["dtypes"]), dict(meta["shapes"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{where!r} has corrupt metadata: {exc}") from exc
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{where!r} uses format_version {version!r}; this DiffCore reads version "
            f"{FORMAT_VERSION}"
        )
    if kind not in _KINDS:
        raise ValueError(f"{where!r} has unknown kind {kind!r}")
    if set(dtypes) != set(arrays) or set(shapes) != set(arrays):
        missing = sorted(set(dtypes) - set(arrays))
        extra = sorted(set(arrays) - set(dtypes))
        raise ValueError(
            f"{where!r} does not match its metadata: missing arrays {missing}, "
            f"unlisted arrays {extra}"
        )
    for name, arr in arrays.items():
        if arr.dtype.str != dtypes[name] or list(arr.shape) != list(shapes[name]):
            raise ValueError(
                f"{where!r}: array {name!r} has dtype {arr.dtype.str} and shape "
                f"{list(arr.shape)}, metadata says {dtypes[name]} and {shapes[name]}"
            )
    return arrays, meta


def _unflatten_optimizer(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    state: dict[int, dict[str, np.ndarray]] = {}
    groups: dict[int, dict[str, Any]] = {}
    for name, arr in arrays.items():
        parts = name.split(".", 2)
        if len(parts) != 3 or parts[0] not in ("state", "param_groups"):
            raise ValueError(f"unexpected entry {name!r} in an optimizer checkpoint")
        top, index, key = parts
        try:
            i = int(index)
        except ValueError:
            raise ValueError(f"unexpected entry {name!r} in an optimizer checkpoint") from None
        target = state if top == "state" else groups
        target.setdefault(i, {})[key] = arr
    group_list = []
    for i in range(len(groups)):
        if i not in groups:
            raise ValueError(f"optimizer checkpoint is missing param_groups.{i}")
        group = groups[i]
        group["params"] = group.get("params", np.zeros(0, np.int64)).tolist()
        group_list.append(group)
    return {"state": state, "param_groups": group_list}


def _load(path: str | PathLike[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(state_dict, metadata)``; the state is nested for optimizer checkpoints."""
    arrays, meta = _read(path)
    if meta["kind"] == "optimizer":
        return _unflatten_optimizer(arrays), meta
    return arrays, meta


def load(path: str | PathLike[str]) -> dict[str, Any]:
    """Read a file written by :func:`save` with ``np.load(allow_pickle=False)``, validate the
    metadata (every field present, format version, dtypes, shapes) and return the state dict.
    Corrupt or foreign files raise ``ValueError`` with a useful message (D24, D80).

    A module checkpoint gives a flat ``{dotted_name: ndarray}`` dict. An optimizer checkpoint
    gives ``{'state': {index: {name: ndarray}}, 'param_groups': [...]}``, ready for
    ``Optimizer.load_state_dict``. A missing file raises ``FileNotFoundError``."""
    return _load(path)[0]
