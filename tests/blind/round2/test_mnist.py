"""Blind offline tests for the pinned MNIST cache."""

import gzip
import socket
import struct

import pytest

from diffcore.data import load_mnist

pytestmark = pytest.mark.reference


def _write_idx_cache(cache):
    for prefix, count in [("train", 4), ("t10k", 2)]:
        pixels = bytes(index % 256 for index in range(count * 28 * 28))
        images = struct.pack(">IIII", 2051, count, 28, 28) + pixels
        labels = struct.pack(">II", 2049, count) + bytes(range(count))
        (cache / f"{prefix}-images-idx3-ubyte.gz").write_bytes(gzip.compress(images, mtime=0))
        (cache / f"{prefix}-labels-idx1-ubyte.gz").write_bytes(gzip.compress(labels, mtime=0))


def test_load_mnist_rejects_valid_idx_with_unpinned_checksum(tmp_path, monkeypatch):
    """D23, D33: cache reads reject structurally valid IDX files with mismatched digests."""
    _write_idx_cache(tmp_path)
    monkeypatch.setenv("DIFFCORE_DATA", str(tmp_path))

    def unexpected_network(*args, **kwargs):
        pytest.fail("the offline MNIST test attempted to access the network")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_network)
    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_network)
    with pytest.raises(
        (OSError, RuntimeError, ValueError), match=r"(?i)checksum|sha[- ]?256|digest|hash"
    ):
        load_mnist("train", download=False)
