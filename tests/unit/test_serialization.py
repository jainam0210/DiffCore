"""Serialization (D24): .npz + JSON metadata, round trips and rejection of foreign files."""

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, optim, serialization


def _mlp() -> nn.Module:
    return nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))


def _meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        return json.loads(npz["__diffcore_meta__"].tobytes().decode("utf-8"))


def _write_npz(path: Path, arrays: dict[str, np.ndarray], meta: dict | bytes | None) -> None:
    """Hand-build an archive (to fabricate corrupt metadata)."""
    if meta is not None:
        raw = meta if isinstance(meta, bytes) else json.dumps(meta).encode()
        arrays = {**arrays, "__diffcore_meta__": np.frombuffer(raw, dtype=np.uint8)}
    with zipfile.ZipFile(path, "w") as zf:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=True)
            zf.writestr(name + ".npy", buf.getvalue())


# ------------------------------------------------------------------ round trips
def test_module_state_round_trip(tmp_path: Path) -> None:
    model = _mlp()
    model.register_buffer("steps", np.array(5, dtype=np.int64))
    path = tmp_path / "model.npz"
    dc.save(model.state_dict(), path)
    loaded = dc.load(path)
    assert list(loaded) == list(model.state_dict())
    for k, v in model.state_dict().items():
        assert loaded[k].dtype == v.dtype and loaded[k].shape == v.shape
        np.testing.assert_array_equal(loaded[k], v)


def test_metadata_contents(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save({"w": np.zeros((2, 3), np.float32), "n": np.array(4)}, path)
    meta = _meta(path)
    assert meta["format_version"] == serialization.FORMAT_VERSION == 1
    assert meta["diffcore_version"] == dc.__version__
    assert meta["kind"] == "module"
    assert meta["shapes"] == {"w": [2, 3], "n": []}
    assert set(meta["dtypes"]) == {"w", "n"}


def test_file_is_uncompressed_and_written_exactly_at_path(tmp_path: Path) -> None:
    path = tmp_path / "weights.ckpt"  # no .npz suffix is appended
    dc.save(_mlp().state_dict(), str(path))
    assert sorted(os.listdir(tmp_path)) == ["weights.ckpt"]  # no temp file left behind
    with zipfile.ZipFile(path) as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())


def test_overwrite_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save({"a": np.zeros(1)}, path)
    dc.save({"b": np.ones(2)}, path)
    assert list(dc.load(path)) == ["b"]


def test_tensors_and_names_needing_care(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save({"file": dc.ones(2), "0.weight": np.zeros(1), "x.npy": np.ones(1)}, path)
    loaded = dc.load(path)
    assert set(loaded) == {"file", "0.weight", "x.npy"}
    np.testing.assert_array_equal(loaded["file"], np.ones(2, np.float32))


def test_name_with_and_without_npy_suffix_keep_their_own_values(tmp_path: Path) -> None:
    """R1: NpzFile resolves "x.npy" to the member of "x", so both names used to load as 1."""
    path = tmp_path / "m.npz"
    state = {"x": np.array(1), "x.npy": np.array(2), "x.npy.npy": np.array(3)}
    for items in (state, dict(reversed(state.items()))):
        dc.save(items, path)
        assert {k: int(v) for k, v in dc.load(path).items()} == {"x": 1, "x.npy": 2, "x.npy.npy": 3}


@pytest.mark.parametrize(
    "state",
    [
        {"x.y": np.array(1), "x": {"y": np.array(2)}},
        {"x": {"y": np.array(2)}, "x.y": np.array(1)},
        {"0": np.array(1), 0: np.array(2)},
        {"x": [np.array(1)], "x.0": np.array(2)},
    ],
)
def test_colliding_names_are_rejected_before_writing(tmp_path: Path, state: dict) -> None:
    """R1: names that flatten to the same dotted name used to overwrite each other."""
    path = tmp_path / "m.npz"
    dc.save({"kept": np.ones(2)}, path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="duplicate state_dict name"):
        dc.save(state, path)
    assert path.read_bytes() == before and os.listdir(tmp_path) == ["m.npz"]


def test_name_with_nul_is_rejected(tmp_path: Path) -> None:
    """A ZIP member name ends at the first NUL, so the array would come back under another name."""
    with pytest.raises(ValueError, match="invalid state_dict key"):
        dc.save({"a\0b": np.ones(1)}, tmp_path / "m.npz")


def test_float_list_named_like_params_is_not_truncated(tmp_path: Path) -> None:
    """Only the integer index list of an optimizer group is stored as int64."""
    path = tmp_path / "m.npz"
    dc.save({"hyperparams": [0.5, 0.25], "params": [0.75]}, path)
    loaded = dc.load(path)
    assert {k: float(v) for k, v in loaded.items()} == {
        "hyperparams.0": 0.5,
        "hyperparams.1": 0.25,
        "params.0": 0.75,
    }


def test_module_save_load(tmp_path: Path) -> None:
    src, dst = _mlp(), _mlp()
    src.save(tmp_path / "mlp.npz")
    dst.load(tmp_path / "mlp.npz")
    x = dc.randn(5, 3)
    np.testing.assert_array_equal(src(x).data, dst(x).data)


def _grouped_sgd(model: nn.Module, lr: float) -> optim.SGD:
    ps = list(model.parameters())
    groups = [{"params": ps[:2]}, {"params": ps[2:], "lr": 3 * lr}]
    return optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)


def test_optimizer_round_trip(tmp_path: Path) -> None:
    model = _mlp()
    opt = _grouped_sgd(model, 0.1)
    for p in model.parameters():
        p.grad = np.ones_like(p.data)
    opt.step()
    path = tmp_path / "opt.npz"
    dc.save(opt.state_dict(), path, kind="optimizer")
    assert _meta(path)["kind"] == "optimizer"
    loaded = dc.load(path)
    assert set(loaded) == {"state", "param_groups"}
    assert sorted(loaded["state"]) == [0, 1, 2, 3]
    assert loaded["param_groups"][1]["params"] == [2, 3]
    fresh = _grouped_sgd(_mlp(), 0.5)
    fresh.load_state_dict(loaded)
    assert fresh.param_groups[1]["lr"] == pytest.approx(0.3)
    assert fresh.param_groups[0]["nesterov"] is True
    for i in range(4):
        np.testing.assert_array_equal(
            fresh.state[i]["momentum_buffer"], opt.state[i]["momentum_buffer"]
        )


# ------------------------------------------------------------------ save-side validation
def test_save_rejects_bad_input(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    with pytest.raises(ValueError, match="kind must be one of"):
        dc.save({}, path, kind="model")
    with pytest.raises(TypeError, match="mapping"):
        dc.save([np.ones(1)], path)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not numeric"):
        dc.save({"a": np.array(["text"])}, path)
    with pytest.raises(TypeError, match="not numeric"):
        dc.save({"a": np.array([object()], dtype=object)}, path)
    with pytest.raises(ValueError, match="reserved"):
        dc.save({"__diffcore_meta__": np.ones(1)}, path)
    with pytest.raises(TypeError, match="keys must be strings"):
        dc.save({(1, 2): np.ones(1)}, path)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="invalid state_dict key"):
        dc.save({"a/b": np.ones(1)}, path)
    assert not path.exists()


# ------------------------------------------------------------------ load-side rejection
def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no such checkpoint"):
        dc.load(tmp_path / "absent.npz")


def test_garbage_bytes(tmp_path: Path) -> None:
    path = tmp_path / "junk.npz"
    path.write_bytes(b"this is not a zip file at all" * 10)
    with pytest.raises(ValueError, match="not a valid DiffCore checkpoint"):
        dc.load(path)


def test_truncated_file(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save(_mlp().state_dict(), path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="not a valid DiffCore checkpoint"):
        dc.load(path)


def test_flipped_byte_in_member_data(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save({"w": np.arange(64, dtype=np.float64)}, path)
    data = bytearray(path.read_bytes())
    i = data.index(np.arange(64, dtype=np.float64)[10:12].tobytes())
    data[i] ^= 0xFF  # CRC mismatch on read
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not a valid DiffCore checkpoint"):
        dc.load(path)


def test_bare_npy_file(tmp_path: Path) -> None:
    path = tmp_path / "a.npy"
    np.save(path, np.ones(3))
    with pytest.raises(ValueError, match="single .npy array"):
        dc.load(path)


def _npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, arr, allow_pickle=False)
    return buf.getvalue()


def test_duplicate_zip_member(tmp_path: Path) -> None:
    """R1: the loader used to pick the last of two members with one name."""
    path = tmp_path / "m.npz"
    dc.save({"w": np.array(1)}, path)
    with zipfile.ZipFile(path, "a") as zf, pytest.warns(UserWarning, match="Duplicate name"):
        zf.writestr("w.npy", _npy(np.array(2)))
    with pytest.raises(ValueError, match=r"duplicate archive members \['w.npy'\]"):
        dc.load(path)


def test_foreign_zip_member(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    dc.save({"w": np.array(1)}, path)
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("w", b"not an array")
    with pytest.raises(ValueError, match="member 'w' is not a .npy array"):
        dc.load(path)


def test_trailing_bytes_in_a_member(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    meta = json.dumps(_good_meta({"w": np.array(1)})).encode()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("w.npy", _npy(np.array(1)) + b"extra")
        zf.writestr("__diffcore_meta__.npy", _npy(np.frombuffer(meta, dtype=np.uint8)))
    with pytest.raises(ValueError, match="member 'w.npy' has trailing bytes"):
        dc.load(path)


def test_plain_npz_without_metadata(tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, weight=np.ones(2))
    with pytest.raises(ValueError, match="not written by diffcore.save"):
        dc.load(path)


def test_metadata_not_json(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    _write_npz(path, {"w": np.ones(1)}, b"{not json")
    with pytest.raises(ValueError, match="corrupt metadata"):
        dc.load(path)


def test_metadata_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    _write_npz(path, {"w": np.ones(1)}, {"format_version": 1})
    with pytest.raises(ValueError, match="corrupt metadata"):
        dc.load(path)


def test_diffcore_version_is_required(tmp_path: Path) -> None:
    """D80: a checkpoint written by dc.save that lacks only ``diffcore_version`` is rejected."""
    path = tmp_path / "m.npz"
    dc.save(_mlp().state_dict(), path)
    with np.load(path, allow_pickle=False) as npz:
        arrays = {name: npz[name] for name in npz.files if name != "__diffcore_meta__"}
    meta = _meta(path)
    _write_npz(path, arrays, meta)
    assert dc.load(path).keys() == arrays.keys()  # the rewritten archive itself is valid
    del meta["diffcore_version"]
    _write_npz(path, arrays, meta)
    with pytest.raises(ValueError, match=r"missing metadata field\(s\) \['diffcore_version'\]"):
        dc.load(path)


def _good_meta(arrays: dict[str, np.ndarray], **changes) -> dict:
    meta = {
        "format_version": 1,
        "diffcore_version": dc.__version__,
        "kind": "module",
        "dtypes": {k: a.dtype.str for k, a in arrays.items()},
        "shapes": {k: list(a.shape) for k, a in arrays.items()},
    }
    meta.update(changes)
    return meta


def test_future_format_version(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    arrays = {"w": np.ones(1)}
    _write_npz(path, arrays, _good_meta(arrays, format_version=2))
    with pytest.raises(ValueError, match="format_version 2"):
        dc.load(path)


def test_unknown_kind(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    arrays = {"w": np.ones(1)}
    _write_npz(path, arrays, _good_meta(arrays, kind="dataset"))
    with pytest.raises(ValueError, match="unknown kind 'dataset'"):
        dc.load(path)


def test_metadata_lists_missing_array(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    arrays = {"w": np.ones(1)}
    meta = _good_meta({**arrays, "b": np.ones(2)})
    _write_npz(path, arrays, meta)
    with pytest.raises(ValueError, match=r"missing arrays \['b'\]"):
        dc.load(path)


def test_metadata_dtype_or_shape_disagrees(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    arrays = {"w": np.ones((2, 2))}
    _write_npz(path, arrays, _good_meta({"w": np.ones((2, 2), np.float32)}))
    with pytest.raises(ValueError, match="array 'w' has dtype <f8"):
        dc.load(path)
    _write_npz(path, arrays, _good_meta({"w": np.ones(4)}))
    with pytest.raises(ValueError, match=r"shape \[2, 2\]"):
        dc.load(path)


def test_pickled_object_array_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    arrays = {"w": np.array([{"evil": 1}], dtype=object)}
    _write_npz(path, arrays, _good_meta({"w": np.ones(1)}))
    with pytest.raises(ValueError, match="not a valid DiffCore checkpoint"):
        dc.load(path)


def test_optimizer_file_has_foreign_entry(tmp_path: Path) -> None:
    path = tmp_path / "o.npz"
    arrays = {"weights": np.ones(1)}
    _write_npz(path, arrays, _good_meta(arrays, kind="optimizer"))
    with pytest.raises(ValueError, match="unexpected entry 'weights'"):
        dc.load(path)


def test_save_refuses_non_optimizer_layout_for_optimizer_kind(tmp_path: Path) -> None:
    """D54: save rejects what load would reject, and writes nothing."""
    path = tmp_path / "o.npz"
    for bad in ({"weights": np.ones(1)}, {"state": {}, "param_groups": [], "extra": np.ones(1)}):
        with pytest.raises(ValueError, match="unexpected entry"):
            dc.save(bad, path, kind="optimizer")
    assert list(tmp_path.iterdir()) == []


def _adam_state() -> dict:
    model = _mlp()
    opt = optim.Adam(model.parameters())
    for p in model.parameters():
        p.grad = np.ones_like(p.data)
    opt.step()
    return opt.state_dict()


def _drop_moment(sd: dict) -> None:
    del sd["state"][1]["exp_avg"]


def _float_step(sd: dict) -> None:
    sd["state"][1]["step"] = np.array(1.7)


def _repeat_index(sd: dict) -> None:
    sd["param_groups"][0]["params"] = [0, 1, 1, 3]


def _bad_betas(sd: dict) -> None:
    sd["param_groups"][0]["betas"] = 0.9


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (dict.clear, "'state' and 'param_groups'"),
        (_drop_moment, r"parameter 1 lacks \['exp_avg'\]"),
        (_float_step, "step.*int64 scalar"),
        (_repeat_index, "more than once"),
        (_bad_betas, "'betas'.*pair"),
    ],
)
def test_malformed_optimizer_state_never_replaces_or_loads(tmp_path: Path, damage, match) -> None:
    """R6: save refuses it and keeps the existing file; load refuses a file that holds it."""
    path = tmp_path / "o.npz"
    good = _adam_state()
    dc.save(good, path, kind="optimizer")
    before = path.read_bytes()
    bad = dc.load(path)
    damage(bad)
    with pytest.raises(ValueError, match=match):
        dc.save(bad, path, kind="optimizer")
    assert path.read_bytes() == before and os.listdir(tmp_path) == ["o.npz"]

    flat: dict[str, np.ndarray] = {}
    serialization._flatten(bad, "", flat)
    _write_npz(path, flat, _good_meta(flat, kind="optimizer"))
    with pytest.raises(ValueError, match=match):
        dc.load(path)


def test_module_load_rejects_optimizer_file(tmp_path: Path) -> None:
    model = _mlp()
    path = tmp_path / "o.npz"
    dc.save(optim.Adam(model.parameters()).state_dict(), path, kind="optimizer")
    with pytest.raises(ValueError, match="holds a 'optimizer' checkpoint"):
        model.load(path)


# ------------------------------------------------------------------ Module.load mismatches
def test_module_load_reports_missing_unexpected_shape_and_dtype(tmp_path: Path) -> None:
    src = _mlp()
    sd = src.state_dict()
    del sd["0.bias"]
    sd["extra.weight"] = np.zeros(2, np.float32)
    sd["2.weight"] = np.zeros((7, 4), np.float32)
    sd["2.bias"] = sd["2.bias"].astype(np.float64)
    path = tmp_path / "bad.npz"
    dc.save(sd, path)
    target = _mlp()
    before = target.state_dict()
    with pytest.raises(RuntimeError) as info:
        target.load(path)
    msg = str(info.value)
    assert "Missing key(s): '0.bias'" in msg
    assert "Unexpected key(s): 'extra.weight'" in msg
    assert "size mismatch for '2.weight': checkpoint shape (7, 4), model shape (2, 4)" in msg
    assert "dtype mismatch for '2.bias': checkpoint dtype float64, model dtype float32" in msg
    for k, v in target.state_dict().items():
        np.testing.assert_array_equal(v, before[k])


def test_module_load_non_strict(tmp_path: Path) -> None:
    sd = _mlp().state_dict()
    del sd["2.bias"]
    path = tmp_path / "partial.npz"
    dc.save(sd, path)
    target = _mlp()
    target.load(path, strict=False)
    np.testing.assert_array_equal(target[0].weight.data, sd["0.weight"])
