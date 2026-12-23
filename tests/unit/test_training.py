"""Training utilities (D26): fit, evaluate, History and run records."""

import contextlib
import functools
import json
import math
import weakref
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import metrics, nn, optim, training
from diffcore.data import DataLoader, TensorDataset


def mse(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
    """Mean squared error from built primitives (F.mse_loss is lane A's)."""
    return ((out - target) ** 2).mean()


def _data(n: int = 64, seed: int = 0) -> TensorDataset:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3)).astype(np.float32)
    y = (x @ np.array([[1.0], [-2.0], [0.5]], np.float32) + 0.3).astype(np.float32)
    return TensorDataset(x, y)


def _setup(seed: int = 0):
    dc.manual_seed(seed)
    model = nn.Linear(3, 1)
    return model, optim.SGD(model.parameters(), lr=0.1)


class ModeRecorder(nn.Module):
    """Linear model that records its training flag and grad mode at every call."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 1)
        self.calls: list[tuple[bool, bool]] = []

    def forward(self, x: dc.Tensor) -> dc.Tensor:
        self.calls.append((self.training, dc.is_grad_enabled()))
        return self.lin(x)


def test_fit_reduces_loss_and_fills_history(capsys: pytest.CaptureFixture[str]) -> None:
    model, opt = _setup()
    loader = DataLoader(_data(), batch_size=16, shuffle=True, seed=0)
    val = DataLoader(_data(32, seed=1), batch_size=8)
    history = training.fit(model, loader, mse, opt, epochs=5, val_loader=val, metrics=("mse", "r2"))
    assert isinstance(history, training.History)
    assert len(history.train_loss) == len(history.val_loss) == len(history.epoch_time) == 5
    assert set(history.metrics) == {"mse", "r2", "val_mse", "val_r2"}
    assert all(len(v) == 5 for v in history.metrics.values())
    assert history.train_loss[-1] < 0.1 * history.train_loss[0]
    assert history.metrics["val_r2"][-1] > 0.9
    assert all(t > 0 for t in history.epoch_time)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 5
    assert lines[0].startswith("epoch 1/5: train_loss ")
    assert "val_loss" in lines[0] and "val_r2" in lines[0]


def test_epoch_loss_is_sample_weighted_mean() -> None:
    model, _ = _setup()
    opt = optim.SGD(model.parameters(), lr=0.0)  # no learning: every batch sees one model
    loader = DataLoader(_data(10), batch_size=4)  # batches of 4, 4, 2
    history = training.fit(model, loader, mse, opt, epochs=1)
    x, y = _data(10).arrays
    with dc.no_grad():
        full = mse(model(dc.tensor(x)), dc.tensor(y)).item()
    assert history.train_loss[0] == pytest.approx(full, rel=1e-6)


def test_train_metrics_are_computed_on_whole_epoch() -> None:
    model, _ = _setup()
    opt = optim.SGD(model.parameters(), lr=0.0)
    x, y = _data(10).arrays
    history = training.fit(model, DataLoader(_data(10), batch_size=3), mse, opt, 1, metrics=["r2"])
    with dc.no_grad():
        expected = metrics.r2(model(dc.tensor(x)), y)
    assert history.metrics["r2"][0] == pytest.approx(expected, rel=1e-6)


def test_modes_switch_and_validation_has_no_grad() -> None:
    dc.manual_seed(0)
    model = ModeRecorder()
    opt = optim.SGD(model.parameters(), lr=0.01)
    loader = DataLoader(_data(8), batch_size=4)
    training.fit(model, loader, mse, opt, epochs=2, val_loader=DataLoader(_data(4), batch_size=4))
    # per epoch: 2 training calls (train mode, grad on), 1 validation call (eval, no grad)
    assert model.calls == [(True, True), (True, True), (False, False)] * 2
    assert model.training is True  # restored by evaluate, as fit left it


def test_custom_metric_callable_and_name() -> None:
    model, opt = _setup()

    def max_error(out: dc.Tensor, tgt: dc.Tensor) -> float:
        return float(np.abs(out.data - tgt.data).max())

    history = training.fit(
        model, DataLoader(_data(), batch_size=32), mse, opt, 2, metrics=[max_error]
    )
    assert list(history.metrics) == ["max_error"]


def test_scheduler_is_stepped_once_per_epoch() -> None:
    model, opt = _setup()
    sched = optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    training.fit(model, DataLoader(_data(), batch_size=16), mse, opt, epochs=3, scheduler=sched)
    assert sched.last_epoch == 3
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * 0.5**3)


def test_log_every_prints_running_loss(capsys: pytest.CaptureFixture[str]) -> None:
    model, opt = _setup()
    training.fit(model, DataLoader(_data(64), batch_size=8), mse, opt, epochs=1, log_every=4)
    out = capsys.readouterr().out
    assert "epoch 1 batch 4/8: loss" in out and "epoch 1 batch 8/8: loss" in out


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1.0, "1.000"),
        (0.5, "0.5000"),
        (0.683333333, "0.6833"),
        (12.3, "12.30"),
        (1234.4, "1234"),
        (123456.0, "1.235e+05"),
        (0.00012, "0.0001200"),
        (1e-5, "1.000e-05"),
        (0.0, "0.000"),
        (math.inf, "inf"),
        (math.nan, "nan"),
    ],
)
def test_loss_text_has_four_significant_digits(value: float, text: str) -> None:
    assert training._loss_text(value) == text


def test_printed_precision_is_fixed(capsys: pytest.CaptureFixture[str]) -> None:
    """D72: a metric of exactly 1 and one of 0.683333 print with the same 4 decimals, losses with
    4 significant digits, and History keeps the full precision."""
    model, opt = _setup()
    values = iter([1.0, 0.68333333, 0.995, 0.0])

    def score(out: dc.Tensor, target: dc.Tensor) -> float:
        return next(values)

    def loss_fn(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
        return (out * 0.0).sum() + 0.5

    history = training.fit(
        model,
        DataLoader(_data(8), batch_size=4),
        loss_fn,
        opt,
        epochs=2,
        val_loader=DataLoader(_data(4), batch_size=4),
        metrics=[score],
        log_every=2,
    )
    lines = [line.rsplit(" (", 1)[0] for line in capsys.readouterr().out.splitlines()]
    assert lines == [
        "  epoch 1 batch 2/2: loss 0.5000",
        "epoch 1/2: train_loss 0.5000, score 1.0000, val_loss 0.5000, val_score 0.6833",
        "  epoch 2 batch 2/2: loss 0.5000",
        "epoch 2/2: train_loss 0.5000, score 0.9950, val_loss 0.5000, val_score 0.0000",
    ]
    assert history.metrics["val_score"] == [0.68333333, 0.0]


def test_fit_errors() -> None:
    model, opt = _setup()
    loader = DataLoader(_data(), batch_size=16)
    with pytest.raises(ValueError, match="unknown metric 'f1'"):
        training.fit(model, loader, mse, opt, 1, metrics=["f1"])
    with pytest.raises(TypeError, match="name or a callable"):
        training.fit(model, loader, mse, opt, 1, metrics=[3])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="duplicate metric"):
        training.fit(model, loader, mse, opt, 1, metrics=["mse", "mse"])
    with pytest.raises(ValueError, match="non-negative"):
        training.fit(model, loader, mse, opt, -1)
    empty = DataLoader(_data(3), batch_size=4, drop_last=True)
    with pytest.raises(ValueError, match="no batches"):
        training.fit(model, empty, mse, opt, 1)
    with pytest.raises(ValueError, match="no batches"):
        training.evaluate(model, empty, mse)


def test_zero_epochs_returns_empty_history() -> None:
    model, opt = _setup()
    history = training.fit(model, DataLoader(_data(), batch_size=16), mse, opt, 0)
    assert history == training.History()


def test_evaluate_restores_mode_and_builds_no_graph() -> None:
    model, _ = _setup()
    model.train()
    result = training.evaluate(model, DataLoader(_data(), batch_size=10), mse, ["mae"])
    assert set(result) == {"loss", "mae"}
    assert model.training is True
    model.eval()
    training.evaluate(model, DataLoader(_data(), batch_size=10), mse)
    assert model.training is False
    assert all(p.grad is None for p in model.parameters())


def test_evaluate_loss_is_sample_weighted_mean() -> None:
    """A short last batch counts by its size: batch losses 0 (two samples) and 9 (one sample)
    average to 3, not to the 4.5 of an unweighted mean over batches."""
    x = np.array([[0.0], [0.0], [3.0]])
    loader = DataLoader(TensorDataset(x, np.zeros_like(x)), batch_size=2)
    assert training.evaluate(nn.Sequential(), loader, mse)["loss"] == 3.0


LOGITS = np.array([[0.0, 0.0], [2.0, 0.0]])
LABELS = np.array([0, 1])
WEIGHTED = {  # one loss spelled in every built-in form; the NLL ones get log-probabilities
    "module": lambda w: nn.CrossEntropyLoss(weight=w),
    "partial": lambda w: functools.partial(F.cross_entropy, weight=w),
    "nll-module": lambda w: nn.NLLLoss(weight=w),
    "nll-partial": lambda w: functools.partial(F.nll_loss, weight=w),
}


def _identity_linear(log_probs: bool) -> nn.Module:
    """A trainable identity, so that ``fit`` has a graph; optionally followed by log_softmax."""
    lin = nn.Linear(2, 2, bias=False)
    lin.weight = nn.Parameter(np.eye(2))
    return nn.Sequential(lin, nn.LogSoftmax(1)) if log_probs else nn.Sequential(lin)


@pytest.mark.parametrize("form", sorted(WEIGHTED))
@pytest.mark.parametrize(
    ("weight", "expected"), [([1.0, 9.0], 1.983550), ([0.0, 1.0], 2.126928), ([2.0, 0.0], 0.693147)]
)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_weighted_loss_does_not_depend_on_batches(form, weight, expected, batch_size) -> None:
    """R5: the epoch loss divides by the summed target weights, as the loss itself does. The
    singletons used to give 1.410038 for weights [1, 9] and nan when a batch had zero weight."""
    loss_fn = WEIGHTED[form](dc.tensor(weight))
    model = _identity_linear("nll" in form)
    loader = DataLoader(TensorDataset(LOGITS, LABELS), batch_size=batch_size)
    with dc.no_grad():
        full = loss_fn(model(dc.tensor(LOGITS)), dc.tensor(LABELS)).item()
    assert full == pytest.approx(expected, abs=1e-6)
    assert training.evaluate(model, loader, loss_fn)["loss"] == pytest.approx(full, rel=1e-12)
    history = training.fit(
        model, loader, loss_fn, optim.SGD(model.parameters(), lr=0.0), 2, val_loader=loader
    )
    assert history.train_loss == pytest.approx([full, full], rel=1e-12)
    assert history.val_loss == pytest.approx([full, full], rel=1e-12)
    assert np.all(np.isfinite(model[0].weight.data))


def test_running_loss_uses_the_same_denominator(capsys: pytest.CaptureFixture[str]) -> None:
    model = _identity_linear(False)
    loader = DataLoader(TensorDataset(LOGITS, LABELS), batch_size=1)
    loss_fn = nn.CrossEntropyLoss(weight=dc.tensor([0.0, 1.0]))
    training.fit(model, loader, loss_fn, optim.SGD(model.parameters(), lr=0.0), 1, log_every=1)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "  epoch 1 batch 1/2: loss nan"  # nothing to average yet
    assert lines[1] == "  epoch 1 batch 2/2: loss 2.127"


@pytest.mark.filterwarnings("error")
def test_zero_weight_batch_does_not_update_the_model() -> None:
    """Its mean loss is 0/0 and its gradients are nan: one step would destroy every parameter."""
    model = _identity_linear(False)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss(weight=dc.tensor([0.0, 1.0]))
    zero = DataLoader(TensorDataset(LOGITS[:1], LABELS[:1]), batch_size=1)
    history = training.fit(model, zero, loss_fn, opt, 1)
    np.testing.assert_array_equal(model[0].weight.data, np.eye(2))
    assert opt.state == {}
    assert math.isnan(history.train_loss[0])  # as the loss of the full (zero-weight) dataset
    assert math.isnan(training.evaluate(model, zero, loss_fn)["loss"])


def test_zero_weight_batch_still_validates_its_targets() -> None:
    loss_fn = nn.CrossEntropyLoss(weight=dc.tensor([0.0, 0.0]))
    for bad in (-1, 2):
        loader = DataLoader(TensorDataset(LOGITS[:1], np.array([bad])), batch_size=1)
        with pytest.raises(IndexError, match="out of bounds"):
            training.evaluate(nn.Sequential(), loader, loss_fn)
    loader = DataLoader(TensorDataset(LOGITS, LABELS), batch_size=2)
    for shape in ((), (3,), (2, 2)):
        with pytest.raises(ValueError, match="weight must have shape"):
            training.evaluate(nn.Sequential(), loader, nn.CrossEntropyLoss(weight=dc.ones(shape)))


@pytest.mark.parametrize(
    "make", [nn.CrossEntropyLoss, lambda weight: lambda o, t: F.cross_entropy(o, t, weight)]
)
def test_probability_targets_and_custom_callables_count_samples(make) -> None:
    """Probability targets divide by N even with weights (D48). A custom callable cannot tell its
    denominator, so its batch losses are averaged by sample count."""
    weight = dc.tensor([1.0, 9.0])
    targets = np.eye(2)[LABELS]
    loader = DataLoader(TensorDataset(LOGITS, targets), batch_size=1)
    full = F.cross_entropy(dc.tensor(LOGITS), dc.tensor(targets), weight).item()
    got = training.evaluate(nn.Sequential(), loader, make(weight=weight))["loss"]
    assert got == pytest.approx(full, rel=1e-12)


def test_custom_loss_is_the_sample_weighted_mean() -> None:
    """The documented rule for callables that training cannot look into, sums included."""
    x = np.array([[1.0], [1.0], [4.0]])
    loader = DataLoader(TensorDataset(x, np.zeros_like(x)), batch_size=2)
    for loss_fn in (
        lambda o, t: o.sum(),
        type("Own", (nn.CrossEntropyLoss,), {"forward": lambda s, o, t: o.sum()})(dc.ones(2)),
    ):
        assert training.evaluate(nn.Sequential(), loader, loss_fn)["loss"] == (2 * 2 + 4) / 3


@pytest.mark.parametrize("fails", [False, True])
def test_evaluate_restores_each_modules_own_mode(fails: bool) -> None:
    """R14: a frozen BatchNorm inside a training model used to come back in train mode, and the
    next batch moved its running statistics."""
    frozen = nn.Sequential(nn.BatchNorm1d(1), nn.Dropout(0.5))
    model = nn.Sequential(nn.Linear(1, 1), frozen)
    frozen[0].eval()
    before = [m.training for m in model.modules()]
    assert before == [True, True, True, False, True]
    seen: list[bool] = []

    def loss_fn(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
        seen.extend(m.training for m in model.modules())
        if fails:
            raise RuntimeError("on purpose")
        return mse(out, target)

    x = np.ones((4, 1), np.float32)
    loader = DataLoader(TensorDataset(x, x), batch_size=4)
    with pytest.raises(RuntimeError, match="on purpose") if fails else contextlib.nullcontext():
        training.evaluate(model, loader, loss_fn)
    assert seen == [False] * 5
    assert [m.training for m in model.modules()] == before
    model(dc.tensor(x))
    assert frozen[0].running_mean[0] == 0.0

    model.eval()
    frozen.train()  # the other way round: a training child in an eval model
    before = [m.training for m in model.modules()]
    with pytest.raises(RuntimeError, match="on purpose") if fails else contextlib.nullcontext():
        training.evaluate(model, loader, loss_fn)
    assert [m.training for m in model.modules()] == before


@pytest.mark.parametrize("names", [(), ("mse",)])
def test_evaluate_keeps_outputs_only_for_metrics(names: tuple[str, ...]) -> None:
    """Loss-only validation used to hold the outputs of every batch until the end."""
    alive: list[weakref.ref] = []
    most = 0

    def loss_fn(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
        nonlocal most
        alive.append(weakref.ref(out.data))
        most = max(most, sum(r() is not None for r in alive))
        return mse(out, target)

    model, _ = _setup()
    training.evaluate(model, DataLoader(_data(40), batch_size=4), loss_fn, names)
    assert most == 10 if names else most <= 2


def test_evaluate_restores_modes_when_the_loss_raises() -> None:
    """D56: an exception from the loss propagates, and train mode (nested layers too) and grad
    mode are back to what they were."""
    child = nn.Linear(3, 1)
    model = nn.Sequential(child)
    seen: list[tuple[bool, bool, bool]] = []

    def failing_loss(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
        seen.append((model.training, child.training, dc.is_grad_enabled()))
        raise RuntimeError("loss failed on purpose")

    assert model.training and child.training and dc.is_grad_enabled()
    with pytest.raises(RuntimeError, match="loss failed on purpose"):
        training.evaluate(model, DataLoader(_data(4), batch_size=2), failing_loss)
    assert seen == [(False, False, False)]  # it did run in eval mode without grad
    assert model.training is True and child.training is True
    assert dc.is_grad_enabled() is True


def test_classification_accuracy_metric() -> None:
    x = np.array([[2.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 1.0]], np.float32)
    y = np.array([0, 1, 0, 0])

    class Fixed(nn.Module):
        def forward(self, inp: dc.Tensor) -> dc.Tensor:
            return inp

    result = training.evaluate(
        Fixed(),
        DataLoader(TensorDataset(x, y), batch_size=2),
        lambda o, t: o.sum() * 0,
        ["accuracy"],
    )
    assert result["accuracy"] == 0.75


def test_run_record(tmp_path: Path) -> None:
    model, opt = _setup()
    history = training.fit(model, DataLoader(_data(), batch_size=16), mse, opt, 2, metrics=["r2"])
    path = tmp_path / "runs" / "nested" / "run.json"
    record = training.run_record(
        path,
        model=model,
        hyperparameters={"lr": 0.1, "batch_size": np.int64(16), "betas": (0.9, 0.999)},
        seed=0,
        init_scheme="torch default",
        history=history,
        extra={"note": "unit test", "array": np.arange(3)},
    )
    on_disk = json.loads(path.read_text())
    assert on_disk == record
    assert record["seed"] == 0 and record["init_scheme"] == "torch default"
    assert record["hyperparameters"] == {"lr": 0.1, "batch_size": 16, "betas": [0.9, 0.999]}
    assert record["model"] == repr(model)
    assert record["num_parameters"] == 4
    assert record["history"]["train_loss"] == history.train_loss
    assert record["extra"] == {"note": "unit test", "array": [0, 1, 2]}
    env = record["environment"]
    assert env["numpy"] == np.__version__ and env["diffcore"] == dc.__version__
    assert env["python"].count(".") == 2 and env["platform"] and env["cpu"]
    assert "blas" in env["blas"]
    assert record["created_utc"].endswith("+00:00")


def test_run_record_without_history_and_bad_values(tmp_path: Path) -> None:
    model, _ = _setup()
    record = training.run_record(tmp_path / "r.json", model=model, hyperparameters={}, seed=3)
    assert record["history"] is None and record["extra"] == {}
    with pytest.raises(TypeError, match="cannot serialise object"):
        training.run_record(
            tmp_path / "x.json", model=model, hyperparameters={"o": object()}, seed=0
        )


def test_r2_nan_survives_history_round_trip(tmp_path: Path) -> None:
    history = training.History(train_loss=[1.0], metrics={"r2": [math.nan]})
    model, _ = _setup()
    record = training.run_record(
        tmp_path / "r.json", model=model, hyperparameters={}, seed=0, history=history
    )
    assert math.isnan(record["history"]["metrics"]["r2"][0])
