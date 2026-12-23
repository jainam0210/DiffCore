"""MNIST loader (D23, D33): IDX parsing, splits, normalisation, checksums, atomic download,
mirror fallback and cache reuse, all against a fake mirror served by a patched downloader. The
real download is one test marked ``network``."""

import gzip
import hashlib
import shutil
import urllib.error
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from diffcore.data import load_mnist
from diffcore.data import mnist as M

N_TRAIN, N_TEST = M.VAL_SIZE + 3, 7  # three training images remain once val is held out


def _idx_bytes(arr: np.ndarray) -> bytes:
    header = bytes([0, 0, 0x08, arr.ndim]) + b"".join(d.to_bytes(4, "big") for d in arr.shape)
    return header + arr.astype(np.uint8).tobytes()


def _write_idx(path: Path, arr: np.ndarray) -> None:
    with gzip.open(path, "wb", compresslevel=1) as fh:
        fh.write(_idx_bytes(arr))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _images(n: int, offset: int) -> np.ndarray:
    """Each image is identifiable: pixel (0, 0) and (0, 1) encode its index; one pixel is 255."""
    imgs = np.zeros((n, 28, 28), dtype=np.uint8)
    idx = np.arange(n) + offset
    imgs[:, 0, 0], imgs[:, 0, 1], imgs[:, 27, 27] = idx % 256, idx // 256 % 256, 255
    return imgs


@pytest.fixture(scope="module")
def mirror(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """A fake mirror: the four IDX files and an equivalent npz, plus their arrays."""
    d = tmp_path_factory.mktemp("mirror")
    arrays = {
        "x_train": _images(N_TRAIN, 0),
        "y_train": (np.arange(N_TRAIN) % 10).astype(np.uint8),
        "x_test": _images(N_TEST, 100_000),
        "y_test": (np.arange(N_TEST) % 10)[::-1].astype(np.uint8),
    }
    names = {
        "train-images-idx3-ubyte.gz": "x_train",
        "train-labels-idx1-ubyte.gz": "y_train",
        "t10k-images-idx3-ubyte.gz": "x_test",
        "t10k-labels-idx1-ubyte.gz": "y_test",
    }
    for name, key in names.items():
        _write_idx(d / name, arrays[key])
    np.savez(d / "mnist.npz", **arrays)
    urls = {M._IDX_BASE_URL + name: d / name for name in names}
    urls[M._NPZ_URL] = d / "mnist.npz"
    return {"dir": d, "arrays": arrays, "urls": urls}


class FakeDownloader:
    """Serves the fake mirror. ``fail`` maps a URL prefix to an exception to raise,
    ``'corrupt'`` (one byte flipped) or ``'partial'`` (truncated, then a connection reset)."""

    def __init__(self, urls: dict[str, Path]) -> None:
        self.urls = urls
        self.calls: list[str] = []
        self.fail: dict[str, Exception | str] = {}

    def __call__(self, url: str, dest: Path) -> None:
        self.calls.append(url)
        for prefix, how in self.fail.items():
            if url.startswith(prefix):
                if how == "corrupt":
                    data = self.urls[url].read_bytes()
                    dest.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
                    return
                if how == "partial":
                    dest.write_bytes(self.urls[url].read_bytes()[:100])
                    raise ConnectionResetError("connection reset mid-download")
                raise how  # type: ignore[misc]
        shutil.copyfile(self.urls[url], dest)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, mirror: dict) -> FakeDownloader:
    """Pin the fake files' checksums and route downloads to the fake mirror."""
    d = mirror["dir"]
    pinned = {name: (_sha(d / name), "unused-md5") for name in M._IDX_FILES}
    monkeypatch.setattr(M, "_IDX_FILES", pinned)
    monkeypatch.setattr(M, "_NPZ_SHA256", _sha(d / "mnist.npz"))
    downloader = FakeDownloader(mirror["urls"])
    monkeypatch.setattr(M, "_download", downloader)
    monkeypatch.delenv("DIFFCORE_DATA", raising=False)
    return downloader


def _leftovers(cache: Path) -> list[str]:
    return sorted(p.name for p in cache.iterdir()) if cache.exists() else []


# --------------------------------------------------------------------------- IDX parser
@pytest.mark.parametrize("shape", [(5,), (3, 28, 28), (2, 3, 4)])
def test_read_idx_round_trips_synthetic_file(tmp_path: Path, shape: tuple[int, ...]) -> None:
    arr = np.arange(np.prod(shape)).reshape(shape).astype(np.uint8)
    _write_idx(tmp_path / "f.gz", arr)
    out = M._read_idx(tmp_path / "f.gz")
    assert out.dtype == np.uint8 and out.shape == shape
    np.testing.assert_array_equal(out, arr)
    assert out.flags.writeable  # a copy, not a view of the read-only file buffer


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"\x01\x00\x08\x01" + (3).to_bytes(4, "big") + b"abc", "bad magic"),
        (b"\x00\x00\x0d\x01" + (3).to_bytes(4, "big") + b"abc", "type code 0x0d"),
        (b"\x00\x00\x08\x02" + (3).to_bytes(4, "big"), "truncated IDX header"),
        (b"\x00\x00\x08\x01" + (4).to_bytes(4, "big") + b"abc", r"shape \(4,\).*3 data bytes"),
        (b"\x00\x00\x08\x01" + (2).to_bytes(4, "big") + b"abc", r"shape \(2,\).*3 data bytes"),
    ],
)
def test_read_idx_rejects_malformed_files(tmp_path: Path, payload: bytes, match: str) -> None:
    with gzip.open(tmp_path / "bad.gz", "wb") as fh:
        fh.write(payload)
    with pytest.raises(ValueError, match=match):
        M._read_idx(tmp_path / "bad.gz")


# --------------------------------------------------------------------------- splits and scaling
def test_splits_shapes_dtypes_and_order(tmp_path: Path, fake: FakeDownloader, mirror) -> None:
    a = mirror["arrays"]
    x_tr, y_tr = load_mnist("train", root=tmp_path, normalize=False)
    x_va, y_va = load_mnist("val", root=tmp_path, normalize=False)
    x_te, y_te = load_mnist("test", root=tmp_path, normalize=False)
    assert x_tr.shape == (N_TRAIN - M.VAL_SIZE, 784) and x_va.shape == (M.VAL_SIZE, 784)
    assert x_te.shape == (N_TEST, 784)
    for x, y in [(x_tr, y_tr), (x_va, y_va), (x_te, y_te)]:
        assert x.dtype == np.float32 and y.dtype == np.int64
        assert x.flags.c_contiguous
    # train is the first N - 5000 training images, val the last 5000: disjoint and complete
    np.testing.assert_array_equal(np.concatenate([y_tr, y_va]), a["y_train"])
    np.testing.assert_array_equal(
        np.concatenate([x_tr, x_va]), a["x_train"].reshape(N_TRAIN, 784) / np.float32(255)
    )
    np.testing.assert_array_equal(y_te, a["y_test"])
    assert x_tr.max() == 1.0 and x_tr.min() == 0.0


def test_normalize_and_unflattened_layout(tmp_path: Path, fake: FakeDownloader, mirror) -> None:
    raw = mirror["arrays"]["x_test"].astype(np.float32) / np.float32(255)
    x, _ = load_mnist("test", root=tmp_path, flatten=False)
    assert x.shape == (N_TEST, 1, 28, 28) and x.dtype == np.float32
    expected = (raw - np.float32(0.1307)) / np.float32(0.3081)
    np.testing.assert_array_equal(x[:, 0], expected)


def test_invalid_split_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'train', 'val' or 'test'"):
        load_mnist("validation", root=tmp_path, download=False)


def test_training_file_too_small_for_val_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeDownloader
) -> None:
    monkeypatch.setattr(M, "VAL_SIZE", N_TRAIN)
    with pytest.raises(ValueError, match="validation split"):
        load_mnist("val", root=tmp_path)


# --------------------------------------------------------------------------- download and cache
def test_primary_mirror_downloads_idx_files_atomically(tmp_path: Path, fake: FakeDownloader):
    cache = tmp_path / "cache" / "mnist"  # created on demand
    load_mnist("train", root=cache)
    assert fake.calls == [
        M._IDX_BASE_URL + "train-images-idx3-ubyte.gz",
        M._IDX_BASE_URL + "train-labels-idx1-ubyte.gz",
    ]
    assert _leftovers(cache) == ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"]


def test_cache_is_reused_without_network(tmp_path: Path, fake: FakeDownloader) -> None:
    first = load_mnist("test", root=tmp_path)
    n_calls = len(fake.calls)
    fake.fail[""] = urllib.error.URLError("network is down")
    for _ in range(2):
        again = load_mnist("test", root=tmp_path)
        np.testing.assert_array_equal(again[0], first[0])
    assert len(fake.calls) == n_calls  # no further downloads
    np.testing.assert_array_equal(load_mnist("test", root=tmp_path, download=False)[1], first[1])


def test_fallback_mirror_when_primary_fails(tmp_path: Path, fake: FakeDownloader, mirror):
    fake.fail[M._IDX_BASE_URL] = urllib.error.URLError("primary mirror unreachable")
    x, y = load_mnist("val", root=tmp_path, normalize=False, flatten=False)
    assert fake.calls[-1] == M._NPZ_URL
    assert _leftovers(tmp_path) == ["mnist.npz"]
    a = mirror["arrays"]
    np.testing.assert_array_equal(y, a["y_train"][-M.VAL_SIZE :])
    np.testing.assert_array_equal(x[:, 0], a["x_train"][-M.VAL_SIZE :] / np.float32(255))
    # the cached npz now serves every split without the network
    fake.fail[""] = urllib.error.URLError("offline")
    np.testing.assert_array_equal(load_mnist("test", root=tmp_path)[1], a["y_test"])


def test_fallback_gives_the_same_data_as_primary(tmp_path: Path, fake: FakeDownloader) -> None:
    primary = load_mnist("train", root=tmp_path / "a")
    fake.fail[M._IDX_BASE_URL] = TimeoutError("timed out")
    fallback = load_mnist("train", root=tmp_path / "b")
    for p, f in zip(primary, fallback, strict=True):
        np.testing.assert_array_equal(p, f)


def test_checksum_mismatch_on_download_is_rejected(tmp_path: Path, fake: FakeDownloader) -> None:
    fake.fail[""] = "corrupt"  # every mirror serves a file with one byte changed
    with pytest.raises(RuntimeError, match="any mirror") as info:
        load_mnist("test", root=tmp_path)
    message = str(info.value)
    assert message.count("SHA-256 mismatch") == 2  # primary and fallback both rejected
    assert "make_fake_digits" in message
    assert _leftovers(tmp_path) == []  # the corrupt downloads were discarded


def test_corrupt_primary_download_falls_back(tmp_path: Path, fake: FakeDownloader) -> None:
    fake.fail[M._IDX_BASE_URL + "t10k-labels"] = "corrupt"
    load_mnist("test", root=tmp_path)
    # the verified images file is kept; the corrupt labels file never reached the cache
    assert _leftovers(tmp_path) == ["mnist.npz", "t10k-images-idx3-ubyte.gz"]


def test_interrupted_download_leaves_no_partial_file(tmp_path: Path, fake: FakeDownloader):
    fake.fail[""] = "partial"
    with pytest.raises(RuntimeError, match="ConnectionResetError"):
        load_mnist("train", root=tmp_path)
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("which", ["t10k-images-idx3-ubyte.gz", "mnist.npz"])
def test_corrupt_cached_file_is_rejected(
    tmp_path: Path, fake: FakeDownloader, mirror, which: str
) -> None:
    shutil.copyfile(mirror["dir"] / which, tmp_path / which)
    if which != "mnist.npz":
        shutil.copyfile(
            mirror["dir"] / "t10k-labels-idx1-ubyte.gz", tmp_path / "t10k-labels-idx1-ubyte.gz"
        )
    data = bytearray((tmp_path / which).read_bytes())
    data[-1] ^= 0xFF
    (tmp_path / which).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch.*delete it"):
        load_mnist("test", root=tmp_path)
    assert fake.calls == []  # a bad cache is reported, never silently re-downloaded


def test_corrupt_cached_half_of_an_idx_pair_is_rejected(
    tmp_path: Path, fake: FakeDownloader, mirror
) -> None:
    # Only the images file is cached, and it is corrupt: the loader must report it rather than
    # download the labels and then fall back to the npz mirror (D59).
    name = "t10k-images-idx3-ubyte.gz"
    data = bytearray((mirror["dir"] / name).read_bytes())
    data[-1] ^= 0xFF
    (tmp_path / name).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch.*delete it"):
        load_mnist("test", root=tmp_path)
    assert fake.calls == []
    assert _leftovers(tmp_path) == [name]


@pytest.mark.parametrize("download", [True, False])
@pytest.mark.parametrize("with_npz", [True, False])
@pytest.mark.parametrize("name", ["t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"])
def test_corrupt_half_is_reported_before_any_fallback(
    tmp_path: Path, fake: FakeDownloader, mirror, name: str, with_npz: bool, download: bool
) -> None:
    """R19: a valid cached npz, or download=False, used to hide the corrupt file."""
    data = bytearray((mirror["dir"] / name).read_bytes())
    data[-1] ^= 0xFF
    (tmp_path / name).write_bytes(bytes(data))
    if with_npz:
        shutil.copyfile(mirror["dir"] / "mnist.npz", tmp_path / "mnist.npz")
    with pytest.raises(ValueError, match=f"SHA-256 mismatch.*{name}.*delete it"):
        load_mnist("test", root=tmp_path, download=download)
    assert fake.calls == []


def test_valid_half_still_uses_the_cached_npz(tmp_path: Path, fake: FakeDownloader, mirror) -> None:
    for name in ("t10k-images-idx3-ubyte.gz", "mnist.npz"):
        shutil.copyfile(mirror["dir"] / name, tmp_path / name)
    _, labels = load_mnist("test", root=tmp_path, download=False)
    np.testing.assert_array_equal(labels, mirror["arrays"]["y_test"])
    (tmp_path / "mnist.npz").unlink()
    with pytest.raises(FileNotFoundError, match="download=False"):
        load_mnist("test", root=tmp_path, download=False)
    assert fake.calls == []


def test_missing_files_without_download_raise(tmp_path: Path, fake: FakeDownloader) -> None:
    with pytest.raises(FileNotFoundError, match="download=False"):
        load_mnist("train", root=tmp_path, download=False)
    assert fake.calls == []


def test_cache_dir_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeDownloader
) -> None:
    monkeypatch.setenv("DIFFCORE_DATA", str(tmp_path / "env"))
    load_mnist("test")
    assert "t10k-images-idx3-ubyte.gz" in _leftovers(tmp_path / "env")
    load_mnist("test", root=tmp_path / "explicit")  # root wins over the environment
    assert "t10k-images-idx3-ubyte.gz" in _leftovers(tmp_path / "explicit")
    monkeypatch.setenv("DIFFCORE_DATA", "")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert M._cache_dir(None) == tmp_path / "home" / ".cache" / "diffcore" / "mnist"


def test_pinned_checksums_are_well_formed() -> None:
    for sha, md5 in M._IDX_FILES.values():
        assert len(sha) == 64 and len(md5) == 32
        int(sha, 16), int(md5, 16)
    assert len(M._NPZ_SHA256) == 64


# --------------------------------------------------------------------------- real download
def _check_real(load: Callable[..., tuple[np.ndarray, np.ndarray]]) -> None:
    x_tr, y_tr = load("train")
    x_va, y_va = load("val")
    x_te, y_te = load("test", normalize=False, flatten=False)
    assert x_tr.shape == (55_000, 784) and x_va.shape == (5_000, 784)
    assert x_te.shape == (10_000, 1, 28, 28) and y_te.shape == (10_000,)
    assert set(np.unique(y_tr)) == set(range(10)) and y_va.dtype == np.int64
    assert 0.0 <= x_te.min() and x_te.max() == 1.0
    full = np.concatenate([x_tr, x_va])
    assert abs(full.mean()) < 1e-3 and abs(full.std() - 1.0) < 1e-3  # the D23 constants


@pytest.mark.network
def test_real_download_both_mirrors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_real(lambda split, **kw: load_mnist(split, root=tmp_path / "primary", **kw))
    assert sorted(p.name for p in (tmp_path / "primary").iterdir()) == sorted(M._IDX_FILES)
    monkeypatch.setattr(M, "_IDX_BASE_URL", "https://invalid.invalid/mnist/")
    _check_real(lambda split, **kw: load_mnist(split, root=tmp_path / "fallback", **kw))
    assert [p.name for p in (tmp_path / "fallback").iterdir()] == ["mnist.npz"]
    for split in ("train", "test"):
        a = load_mnist(split, root=tmp_path / "primary", download=False)
        b = load_mnist(split, root=tmp_path / "fallback", download=False)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
