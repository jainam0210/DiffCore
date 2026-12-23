"""Safe NPZ/JSON checkpoint round trips and malformed inputs."""

import json
import zipfile

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, serialization

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference

META = "__diffcore_meta__"


def saved_arrays():
    return {
        "branch.weight": np.array([[1.25, -0.5], [2.5, 0.75]], dtype=np.float64),
        "branch.count": np.array(4, dtype=np.int64),
    }


def manifest(arrays, kind):
    return {
        "format_version": 1,
        "diffcore_version": dc.__version__,
        # Test bug, fixed in step 5M: this wrote dtype names ("float64"), but the format stores
        # dtype strings ("<f8"). [missing-library-version] was therefore rejected for its dtypes
        # and passed although the loader accepted a checkpoint without a version.
        "dtypes": {key: array.dtype.str for key, array in arrays.items()},
        "shapes": {key: list(array.shape) for key, array in arrays.items()},
        "kind": kind,
    }


def metadata_array(meta):
    return np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)


def checkpoint(kind):
    """(state dict to save, the flat archive entries it must produce). A module state dict is
    already flat; an optimizer one is nested and stored under dotted names (D54)."""
    arrays = saved_arrays()
    if kind == "module":
        return arrays, arrays
    nested = {
        "state": {0: {"step": arrays["branch.count"], "exp_avg": arrays["branch.weight"]}},
        "param_groups": [{"lr": np.array(0.5), "params": [0]}],
    }
    flat = {
        "state.0.step": arrays["branch.count"],
        "state.0.exp_avg": arrays["branch.weight"],
        "param_groups.0.lr": np.array(0.5),
        "param_groups.0.params": np.array([0], dtype=np.int64),
    }
    return nested, flat


@pytest.mark.parametrize("kind", ["module", "optimizer"])
def test_checkpoint_archive_format_and_round_trip(kind, tmp_path):
    """D24, D54: both checkpoint kinds use uncompressed NPZ arrays and versioned UTF-8 JSON
    metadata; optimizer state is stored under dotted names and loaded back nested."""
    state, original = checkpoint(kind)
    path = tmp_path / "weights.npz"
    dc.save(state, path, kind=kind)
    with zipfile.ZipFile(path) as archive:
        assert all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist())
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {*original, META}
        encoded = archive[META]
        assert encoded.dtype == np.uint8 and encoded.ndim == 1
        metadata = json.loads(encoded.tobytes().decode("utf-8"))
        assert metadata["format_version"] == serialization.FORMAT_VERSION == 1
        assert metadata["diffcore_version"] == dc.__version__
        assert metadata["kind"] == kind
        assert set(metadata["dtypes"]) == set(metadata["shapes"]) == set(original)
        for key, value in original.items():
            assert np.dtype(metadata["dtypes"][key]) == value.dtype
            assert metadata["shapes"][key] == list(value.shape)
            np.testing.assert_array_equal(archive[key], value, strict=True)

    loaded = dc.load(path)
    if kind == "optimizer":
        assert loaded.keys() == {"state", "param_groups"}
        assert list(loaded["state"]) == [0] and loaded["state"][0].keys() == {"step", "exp_avg"}
        assert len(loaded["param_groups"]) == 1 and loaded["param_groups"][0]["params"] == [0]
        loaded = {
            "state.0.step": loaded["state"][0]["step"],
            "state.0.exp_avg": loaded["state"][0]["exp_avg"],
            "param_groups.0.lr": loaded["param_groups"][0]["lr"],
            "param_groups.0.params": np.asarray(loaded["param_groups"][0]["params"], np.int64),
        }
    assert loaded.keys() == original.keys()
    for key, value in original.items():
        np.testing.assert_array_equal(loaded[key], value, strict=True)


def make_module():
    model = nn.Module()
    model.branch = nn.Module()
    model.branch.weight = nn.Parameter(np.array([[1.0, -0.5], [2.5, 0.75]]))
    model.branch.bias = nn.Parameter(np.array([0.4, -0.6]))
    model.branch.register_buffer("count", np.array(4, dtype=np.int64))
    return model


def test_module_save_load_preserves_parameters_and_buffers(tmp_path):
    """D15, D24: Module.save and Module.load round-trip nested trainable and nontrainable state."""
    model = make_module()
    path = tmp_path / "model.npz"
    expected = model.state_dict()
    model.save(path)
    restored = make_module()
    original_parameter = restored.branch.weight
    restored.branch.weight.data[...] = 10
    restored.branch.bias.data[...] = 20
    restored.branch.count[...] = 9
    restored.load(path)
    assert restored.branch.weight is original_parameter and original_parameter.is_leaf
    assert original_parameter.requires_grad
    for key, array in restored.state_dict().items():
        np.testing.assert_array_equal(array, expected[key], strict=True)
    assert restored.state_dict().keys() == expected.keys()


def test_strict_state_load_reports_all_mismatches():
    """D15, D24: one strict load error identifies missing, unexpected, shape and dtype problems."""
    model = make_module()
    invalid = {
        "branch.weight": np.zeros((1, 2), dtype=np.float64),
        "branch.count": np.array(4, dtype=np.float32),
        "surprise": np.array([1.0]),
    }
    with pytest.raises((ValueError, RuntimeError)) as excinfo:
        model.load_state_dict(invalid)
    message = str(excinfo.value).lower()
    for term in (
        "missing",
        "branch.bias",
        "unexpected",
        "surprise",
        "shape",
        "branch.weight",
        "dtype",
        "branch.count",
    ):
        assert term in message


@pytest.mark.parametrize("via_file", [False, True], ids=["state-dict", "npz"])
def test_nonstrict_load_applies_matching_entries(via_file, tmp_path):
    """D15, D24: nonstrict loading tolerates missing and unexpected keys and loads matches."""
    model = make_module()
    initial_bias = model.branch.bias.data.copy()
    new_weight = np.full_like(model.branch.weight.data, 8)
    partial = {"branch.weight": new_weight, "unexpected": np.array(3)}
    if via_file:
        path = tmp_path / "partial.npz"
        dc.save(partial, path)
        model.load(path, strict=False)
    else:
        model.load_state_dict(partial, strict=False)
    np.testing.assert_array_equal(model.branch.weight.data, new_weight, strict=True)
    np.testing.assert_array_equal(model.branch.bias.data, initial_bias, strict=True)


def test_load_rejects_corrupt_archive(tmp_path):
    """D24: an unreadable archive is rejected rather than interpreted as model state."""
    path = tmp_path / "corrupt.npz"
    path.write_bytes(b"PK\x03\x04truncated archive header")
    with pytest.raises((ValueError, RuntimeError, OSError, zipfile.BadZipFile)):
        dc.load(path)


@pytest.mark.parametrize(
    "defect",
    [
        "missing-metadata",
        "wrong-meta-dtype",
        "wrong-meta-rank",
        "invalid-utf8",
        "invalid-json",
        "non-object-json",
        "missing-version",
        "unsupported-version",
        "missing-library-version",
        "unknown-kind",
        "missing-kind",
        "missing-dtypes",
        "missing-shapes",
        "missing-array",
        "unexpected-array",
        "missing-dtype-record",
        "missing-shape-record",
        "dtype-mismatch",
        "shape-mismatch",
        "object-array",
    ],
)
def test_load_rejects_invalid_metadata_or_payload(defect, tmp_path):
    """D2, D24: malformed metadata, inconsistent manifests, and object arrays are rejected."""
    arrays = saved_arrays()
    meta = manifest(arrays, "module")
    key = "branch.weight"
    if defect == "unsupported-version":
        meta["format_version"] += 1
    elif defect == "unknown-kind":
        meta["kind"] = "unrecognized"
    elif defect == "missing-array":
        del arrays[key]
    elif defect == "unexpected-array":
        arrays["surprise"] = np.array(1)
    elif defect == "missing-dtype-record":
        del meta["dtypes"][key]
    elif defect == "missing-shape-record":
        del meta["shapes"][key]
    elif defect == "dtype-mismatch":
        arrays[key] = arrays[key].astype(np.float32)
    elif defect == "shape-mismatch":
        arrays[key] = arrays[key].reshape(4)
    elif defect == "object-array":
        arrays[key] = np.array([None], dtype=object)
        meta = manifest(arrays, "module")
    else:
        missing_fields = {
            "missing-version": "format_version",
            "missing-library-version": "diffcore_version",
            "missing-kind": "kind",
            "missing-dtypes": "dtypes",
            "missing-shapes": "shapes",
        }
        if defect in missing_fields:
            del meta[missing_fields[defect]]
    encoded = metadata_array(meta)
    if defect == "wrong-meta-dtype":
        encoded = encoded.astype(np.int64)
    elif defect == "wrong-meta-rank":
        encoded = encoded.reshape(1, -1)
    elif defect == "invalid-utf8":
        encoded = np.array([255], dtype=np.uint8)
    elif defect == "invalid-json":
        encoded = np.frombuffer(b"{", dtype=np.uint8)
    elif defect == "non-object-json":
        encoded = metadata_array([])
    if defect != "missing-metadata":
        arrays[META] = encoded

    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises((ValueError, RuntimeError)):
        dc.load(path)
