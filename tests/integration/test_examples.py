"""SPEC 4 examples and SPEC 6 benchmark scripts: the acceptance claims that can run offline
(XOR reaches 100% under its documented seed, the spirals loss decreases), every script imports
without running, and every example except the MNIST ones runs end to end with its plots and run
records redirected to a temporary directory. MNIST examples run on ``--synthetic`` data here; no
torch, no network."""

import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted(p.stem for p in (ROOT / "examples").glob("*.py") if not p.stem.startswith("_"))
BENCHMARKS = sorted(
    p.stem for p in (ROOT / "benchmarks").glob("*.py") if not p.stem.startswith("_")
)


def _import(folder: str, name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import ``<folder>/<name>.py`` as a top-level module, as ``python <folder>/<name>.py``
    would resolve its sibling imports (``_common``, ``_bench``, ``mnist_mlp``)."""
    monkeypatch.syspath_prepend(str(ROOT / folder))
    return importlib.import_module(name)


@pytest.fixture
def outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the examples' docs/images and runs/ outputs into ``tmp_path``."""
    common = _import("examples", "_common", monkeypatch)
    monkeypatch.setattr(common, "IMAGES", tmp_path / "images")
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    return tmp_path


def test_expected_scripts_exist() -> None:
    assert EXAMPLES == [
        "init_demo",
        "linear_regression",
        "logistic_regression",
        "mnist_cnn",
        "mnist_mlp",
        "multiclass",
        "xor",
    ]
    assert BENCHMARKS == [
        "autograd_overhead",
        "grad_accuracy",
        "mnist_compare",
        "ops",
        "optimizers",
    ]


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_imports_without_running(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _import("examples", name, monkeypatch)
    assert callable(module.main)
    assert f"python examples/{name}.py" in module.__doc__
    assert capsys.readouterr().out == ""  # importing trains nothing and prints nothing


@pytest.mark.parametrize("name", BENCHMARKS)
def test_benchmark_imports_without_running(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _import("benchmarks", name, monkeypatch)
    assert callable(module.run)
    assert "--quick" in module.__doc__
    assert capsys.readouterr().out == ""


def test_xor_mlp_reaches_100_percent_under_documented_seed(monkeypatch) -> None:
    xor = _import("examples", "xor", monkeypatch)
    _, losses, accuracy = xor.train("mlp", xor.SEED)
    assert xor.SEED == 0
    assert accuracy == 1.0
    assert losses[-1] < 0.01


def test_xor_linear_model_fails(monkeypatch) -> None:
    xor = _import("examples", "xor", monkeypatch)
    _, losses, accuracy = xor.train("linear", xor.SEED)
    assert accuracy <= 0.75  # no line separates XOR: at most 3 of the 4 points
    assert losses[-1] > 0.69  # stuck at about log(2), the loss of predicting 0.5 everywhere


def test_multiclass_loss_decreases(monkeypatch) -> None:
    multiclass = _import("examples", "multiclass", monkeypatch)
    data = multiclass.make_data(0)
    _, history = multiclass.train(data, seed=0, epochs=8)
    loss = np.asarray(history.train_loss)
    assert loss[-1] < 0.5 * loss[0]
    assert history.val_loss[-1] < history.val_loss[0]
    assert history.metrics["val_accuracy"][-1] > 0.8  # chance is 1/3


@pytest.mark.parametrize(
    ("name", "argv"),
    [
        ("linear_regression", []),
        ("logistic_regression", []),
        ("xor", ["--seeds", "2"]),
        ("multiclass", ["--epochs", "3"]),
        ("init_demo", []),
        ("mnist_mlp", ["--synthetic", "--epochs", "1"]),
        ("mnist_mlp", ["--synthetic", "--epochs", "1", "--sweep"]),
        ("mnist_cnn", ["--synthetic", "--epochs", "1", "--limit", "256", "--no-mlp"]),
        ("mnist_cnn", ["--synthetic", "--epochs", "1", "--limit", "256", "--sweep"]),
    ],
)
def test_example_runs_end_to_end(
    name: str, argv: list[str], outputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _import("examples", name, monkeypatch)
    result = module.main(argv)
    records = list((outputs / "runs").rglob("*.json"))
    assert len(records) == 1, records
    if name == "linear_regression":
        assert all(r["pass"] for r in result.values())
    if name == "logistic_regression":
        assert result["train_accuracy"] > 0.95
    if name == "init_demo":
        he, small = result["He"]["activation_std"], result["too small"]["activation_std"]
        assert all(s == 0 for s in result["zero"]["activation_std"])
        assert 0.5 < he[-1] / he[0] < 2.0  # He keeps the scale; too-small init collapses it
        assert small[-1] < 1e-6 * small[0]
    if name.startswith("mnist") and "--sweep" not in argv:
        assert result["identical_predictions_after_load"]
        assert "test_accuracy" in (result["cnn"] if name == "mnist_cnn" else result)
        (record,) = records
        logits = np.load(record.parent / "logits.npy", allow_pickle=False)
        assert logits.shape == (1000, 10)  # the synthetic test split
    if name == "mnist_cnn" and "--sweep" in argv:
        assert set(result["val_accuracy"]) == {"0.001", "0.003"} and result["batch_size"] == 64
    if "--sweep" not in argv and "matplotlib" in sys.modules:  # no viz extra: no plots
        # D60: development runs (here --synthetic) keep their plots in the run directory
        where = records[0].parent if name.startswith("mnist") else outputs / "images"
        assert list(where.glob("*.png"))
        if name.startswith("mnist"):
            assert not (outputs / "images").exists()


def test_mnist_mlp_skip_test_never_loads_test_split(outputs: Path, monkeypatch) -> None:
    mnist_mlp = _import("examples", "mnist_mlp", monkeypatch)
    loaded = []
    real = mnist_mlp.load_split
    monkeypatch.setattr(
        mnist_mlp, "load_split", lambda s, *a, **k: loaded.append(s) or real(s, *a, **k)
    )
    result = mnist_mlp.main(["--synthetic", "--epochs", "1", "--skip-test", "--limit", "500"])
    assert loaded == ["train", "val"]
    assert "test_accuracy" not in result
    assert result["logits_split"] == "val" and result["identical_predictions_after_load"]


def test_mnist_cnn_skip_test_never_loads_test_split(outputs: Path, monkeypatch) -> None:
    mnist_cnn = _import("examples", "mnist_cnn", monkeypatch)
    loaded = []
    real = mnist_cnn.load_split
    monkeypatch.setattr(
        mnist_cnn, "load_split", lambda s, *a, **k: loaded.append(s) or real(s, *a, **k)
    )
    argv = ["--synthetic", "--epochs", "1", "--skip-test", "--limit", "256", "--no-mlp"]
    result = mnist_cnn.main(argv)
    assert loaded == ["train", "val"]
    assert "test_accuracy" not in result["cnn"] and result["logits_split"] == "val"


def test_limit_keeps_the_first_training_images(monkeypatch) -> None:
    mnist_mlp = _import("examples", "mnist_mlp", monkeypatch)
    data = {"train": (np.arange(10), np.arange(10)), "val": (np.arange(3), np.arange(3))}
    limited = mnist_mlp.limit_train(data, 4)
    np.testing.assert_array_equal(limited["train"][0], np.arange(4))
    assert limited["val"] is data["val"] and mnist_mlp.limit_train(data, None) is data
    with pytest.raises(SystemExit, match="--limit"):
        mnist_mlp.limit_train(data, 0)
