"""SPEC 4 / D26 end to end: synthetic y = 3*x1 - 2*x2 + 0.5 + noise, learned by Linear + SGD
through TensorDataset, a shuffled DataLoader and training.fit. The learned parameters must lie
within 0.05 of the truth."""

from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import metrics, nn, optim, training
from diffcore.data import DataLoader, TensorDataset, synthetic

PENDING_A = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="pending lane A: F.mse_loss is a stub"
)
TRUE_W, TRUE_B = (3.0, -2.0), 0.5


def primitive_mse(out: dc.Tensor, target: dc.Tensor) -> dc.Tensor:
    return ((out - target) ** 2).mean()


def _train(loss_fn, tmp_path: Path | None = None) -> tuple[nn.Linear, training.History]:
    dc.manual_seed(0)
    x, y = synthetic.make_regression(n_samples=500, weights=TRUE_W, bias=TRUE_B, noise=0.1, seed=0)
    x_val, y_val = synthetic.make_regression(n_samples=200, weights=TRUE_W, bias=TRUE_B, seed=1)
    train = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True, seed=0)
    val = DataLoader(TensorDataset(x_val, y_val), batch_size=100)
    model = nn.Linear(2, 1)
    opt = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    history = training.fit(model, train, loss_fn, opt, epochs=20, val_loader=val, metrics=["r2"])
    if tmp_path is not None:
        training.run_record(
            tmp_path / "linreg.json",
            model=model,
            hyperparameters={"lr": 0.05, "momentum": 0.9, "batch_size": 32, "epochs": 20},
            seed=0,
            init_scheme="torch default U(-1/sqrt(in), 1/sqrt(in))",
            history=history,
        )
    return model, history


def _check(model: nn.Linear, history: training.History) -> None:
    w, b = model.weight.data[0], model.bias.data[0]
    np.testing.assert_allclose(w, TRUE_W, atol=0.05)
    assert abs(b - TRUE_B) < 0.05
    assert history.metrics["val_r2"][-1] > 0.99
    assert history.train_loss[-1] < history.train_loss[0]
    # final noise floor: noise std 0.1 gives an MSE near 0.01
    assert history.train_loss[-1] < 0.02


def test_linear_regression_recovers_parameters(tmp_path: Path) -> None:
    model, history = _train(primitive_mse, tmp_path)
    _check(model, history)
    assert (tmp_path / "linreg.json").exists()
    x, y = synthetic.make_regression(n_samples=100, weights=TRUE_W, bias=TRUE_B, seed=2)
    with dc.no_grad():
        pred = model(dc.tensor(x))
    assert metrics.r2(pred, y) > 0.99


def test_linear_regression_save_load_predicts_identically(tmp_path: Path) -> None:
    model, _ = _train(primitive_mse)
    model.save(tmp_path / "linreg.npz")
    restored = nn.Linear(2, 1)
    restored.load(tmp_path / "linreg.npz")
    x = dc.randn(10, 2)
    np.testing.assert_array_equal(model(x).data, restored(x).data)


@PENDING_A
def test_linear_regression_with_mse_loss_module() -> None:
    model, history = _train(nn.MSELoss())
    _check(model, history)
