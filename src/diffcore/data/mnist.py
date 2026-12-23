"""MNIST loading with mirrors, checksums and caching (D23, D33, D59, D67).

Sources, tried in order when a file is missing from the cache:

1. Primary: the four IDX gzip files on the PyTorch S3 mirror (``_IDX_BASE_URL``).
2. Fallback: Keras' single ``mnist.npz`` on Google Cloud Storage (``_NPZ_URL``), read with
   ``allow_pickle=False``. Its four arrays are byte-identical to the IDX files.

Every file has a pinned SHA-256, checked after each download (before the file is renamed into
the cache) and again on every load. The checksums were computed from real downloads on
2026-12-19. The MD5s of the IDX files were cross-checked against the ``resources`` list in
torchvision's ``torchvision/datasets/mnist.py`` (pytorch/vision commit 4e0198c): all four match.
torchvision lists no ``mnist.npz``, so that file was cross-checked by content instead: its
``x_train, y_train, x_test, y_test`` arrays equal the parsed IDX arrays element for element.

Downloads go to a temporary file in the cache directory and are renamed atomically, so an
interrupted download never leaves a partial file under the final name. Data is never committed.

Dataset: MNIST by Yann LeCun and Corinna Cortes, licensed CC BY-SA 3.0.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import os
import tempfile
import urllib.request
from os import PathLike
from pathlib import Path

import numpy as np

__all__ = ["load_mnist"]

_IDX_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

# file name -> (SHA-256 from a real download, MD5 from torchvision's mnist.py, which matched)
_IDX_FILES: dict[str, tuple[str, str]] = {
    "train-images-idx3-ubyte.gz": (
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "train-labels-idx1-ubyte.gz": (
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "t10k-images-idx3-ubyte.gz": (
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "9fb629c4189551a2d022fa330f9573f3",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        "ec29112dd5afa0611ce80d1b7f02629c",
    ),
}
_NPZ_FILE = "mnist.npz"
# SHA-256 from a real download; MD5 8a61469f7ea1b51cbae51d4f78837e45 (no torchvision entry).
_NPZ_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

# split -> (images file, labels file) in the IDX layout and (images key, labels key) in the npz
_SOURCES = {
    "train": (("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"), ("x_train", "y_train")),
    "test": (("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"), ("x_test", "y_test")),
}

VAL_SIZE = 5000  # the last 5,000 training images form the fixed validation split (D23, D33)
MEAN, STD = 0.1307, 0.3081  # applied after scaling to [0, 1] (D23)
_TIMEOUT = 60.0  # seconds per network operation


def load_mnist(
    split: str = "train",
    root: str | PathLike[str] | None = None,
    normalize: bool = True,
    flatten: bool = True,
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, labels)`` for ``split`` in ``'train' | 'val' | 'test'``: float32 images
    scaled to [0, 1] and, when ``normalize``, standardised with mean 0.1307 and std 0.3081;
    shape ``(N, 784)`` when ``flatten`` else ``(N, 1, 28, 28)``; int64 labels. ``'val'`` is the
    last 5,000 training images, which ``'train'`` then excludes. Files are cached in ``root``,
    ``$DIFFCORE_DATA`` or ``~/.cache/diffcore/mnist``, downloaded from the primary or fallback
    mirror when ``download``, and verified against pinned SHA-256 checksums (D23).
    ``split`` comes first so ``load_mnist("train")`` works (D33)."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")
    cache = _cache_dir(root)
    images, labels = _raw_split("test" if split == "test" else "train", cache, download)
    if split != "test":
        if len(images) <= VAL_SIZE:
            raise ValueError(
                f"the training file holds {len(images)} images; at least {VAL_SIZE + 1} are "
                f"needed to hold out the {VAL_SIZE}-image validation split"
            )
        cut = len(images) - VAL_SIZE
        part = slice(None, cut) if split == "train" else slice(cut, None)
        images, labels = images[part], labels[part]
    x = images.astype(np.float32) / np.float32(255.0)
    if normalize:
        x = (x - np.float32(MEAN)) / np.float32(STD)
    x = x.reshape(len(x), -1) if flatten else x.reshape(len(x), 1, 28, 28)
    return np.ascontiguousarray(x), labels.astype(np.int64)


# --------------------------------------------------------------------------- cache and sources
def _cache_dir(root: str | PathLike[str] | None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    env = os.environ.get("DIFFCORE_DATA")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "diffcore" / "mnist"


def _raw_split(which: str, cache: Path, download: bool) -> tuple[np.ndarray, np.ndarray]:
    """uint8 images ``(N, 28, 28)`` and labels ``(N,)`` of the ``'train'`` or ``'test'`` file.

    Order: the IDX files if both are cached, else the cached npz, else download (IDX mirror,
    then the npz fallback). Cached files are verified on every load and a mismatch raises. That
    includes one cached IDX file whose partner is missing: it is verified before the cached npz is
    used, before the offline error and before any download (D59, D99)."""
    (img_name, lbl_name), (img_key, lbl_key) = _SOURCES[which]
    idx_paths = [cache / img_name, cache / lbl_name]
    npz_path = cache / _NPZ_FILE
    if all(p.exists() for p in idx_paths):
        return _from_idx(idx_paths)
    for path in idx_paths:  # a cached half of a pair is checked first: a bad cache raises (D99)
        if path.exists():
            _verify(path, _IDX_FILES[path.name][0])
    if npz_path.exists():
        return _from_npz(npz_path, img_key, lbl_key)
    if not download:
        raise FileNotFoundError(
            f"MNIST {which} files not found in {cache} (need {img_name} and {lbl_name}, or "
            f"{_NPZ_FILE}) and download=False. Pass download=True, or use "
            "diffcore.data.synthetic.make_fake_digits for an offline stand-in."
        )
    cache.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    try:
        for path in idx_paths:
            if not path.exists():
                _fetch(_IDX_BASE_URL + path.name, path, _IDX_FILES[path.name][0])
        return _from_idx(idx_paths)
    except (OSError, ValueError) as exc:  # network failure, bad checksum or unreadable file
        errors.append(f"primary mirror {_IDX_BASE_URL}: {type(exc).__name__}: {exc}")
    try:
        _fetch(_NPZ_URL, npz_path, _NPZ_SHA256)
        return _from_npz(npz_path, img_key, lbl_key)
    except (OSError, ValueError) as exc:
        errors.append(f"fallback mirror {_NPZ_URL}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "could not obtain MNIST from any mirror:\n  "
        + "\n  ".join(errors)
        + "\nFor an offline stand-in use diffcore.data.synthetic.make_fake_digits."
    )


def _from_idx(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    for path in paths:
        _verify(path, _IDX_FILES[path.name][0])
    images, labels = _read_idx(paths[0]), _read_idx(paths[1])
    return _check_arrays(images, labels, str(paths[0]))


def _from_npz(path: Path, img_key: str, lbl_key: str) -> tuple[np.ndarray, np.ndarray]:
    _verify(path, _NPZ_SHA256)
    with np.load(path, allow_pickle=False) as archive:
        missing = {img_key, lbl_key} - set(archive.files)
        if missing:
            raise ValueError(f"{path} lacks the arrays {sorted(missing)}")
        images, labels = archive[img_key], archive[lbl_key]
    return _check_arrays(images, labels, str(path))


def _check_arrays(images: np.ndarray, labels: np.ndarray, where: str) -> tuple[np.ndarray, ...]:
    if images.dtype != np.uint8 or labels.dtype != np.uint8:
        raise ValueError(f"{where}: expected uint8 arrays, got {images.dtype} and {labels.dtype}")
    if images.ndim != 3 or images.shape[1:] != (28, 28) or labels.ndim != 1:
        raise ValueError(
            f"{where}: expected images (N, 28, 28) and labels (N,), got {images.shape} and "
            f"{labels.shape}"
        )
    if len(images) != len(labels):
        raise ValueError(f"{where}: {len(images)} images but {len(labels)} labels")
    return images, labels


# --------------------------------------------------------------------------- files
def _read_idx(path: str | PathLike[str]) -> np.ndarray:
    """Parse a gzipped IDX file of unsigned bytes (type code 0x08): a 4-byte big-endian magic
    ``0x0000 08 <ndim>``, then ``ndim`` big-endian uint32 sizes, then the data."""
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 4 or raw[0] != 0 or raw[1] != 0:
        raise ValueError(f"{path}: not an IDX file (bad magic {raw[:4].hex()})")
    if raw[2] != 0x08:
        raise ValueError(f"{path}: IDX type code 0x{raw[2]:02x} is not unsigned byte (0x08)")
    ndim = raw[3]
    header = 4 + 4 * ndim
    if ndim == 0 or len(raw) < header:
        raise ValueError(f"{path}: truncated IDX header")
    dims = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim))
    expected = int(np.prod(dims))
    if len(raw) - header != expected:
        raise ValueError(
            f"{path}: IDX header declares shape {dims} ({expected} bytes) but the file holds "
            f"{len(raw) - header} data bytes"
        )
    return np.frombuffer(raw, dtype=np.uint8, offset=header).reshape(dims).copy()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, expected: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}. The file is "
            "corrupt or not the pinned MNIST release; delete it to download it again."
        )


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` into ``dest``. Tests replace this function to avoid the network."""
    request = urllib.request.Request(url, headers={"User-Agent": "diffcore-mnist-loader"})
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as response, open(dest, "wb") as out:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            out.write(chunk)


def _fetch(url: str, dest: Path, sha256: str) -> None:
    """Download into a temporary file next to ``dest``, verify its SHA-256, then rename it
    atomically to ``dest``. On any failure the temporary file is removed."""
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _download(url, tmp)
        actual = _sha256(tmp)
        if actual != sha256:
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {sha256}, got {actual}; the download "
                "was discarded"
            )
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
