"""Blind full-model forward and backward comparisons."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("architecture", ["cnn", "eval-mlp"])
def test_full_model_matches_torch(torch, assert_ref, copy_parameters, architecture):
    """D11, D15-D17, D19, D21, D27: compare logits, loss, and every trainable gradient."""
    rng = np.random.default_rng(35)
    torch_args = {"device": "cpu", "dtype": torch.float32}
    if architecture == "cnn":
        model = nn.Sequential(
            nn.Conv2d(2, 3, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(18, 4),
        )
        reference = torch.nn.Sequential(
            torch.nn.Conv2d(2, 3, 3, padding=1, **torch_args),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(18, 4, **torch_args),
        )
        inputs = rng.normal(size=(3, 2, 5, 6)).astype(np.float32)
    else:
        model = nn.Sequential(
            nn.Linear(6, 5), nn.BatchNorm1d(5), nn.ReLU(), nn.Dropout(0.65), nn.Linear(5, 4)
        )
        reference = torch.nn.Sequential(
            torch.nn.Linear(6, 5, **torch_args),
            torch.nn.BatchNorm1d(5, **torch_args),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.65),
            torch.nn.Linear(5, 4, **torch_args),
        )
        # Nontrivial running stats make eval distinguishable from fresh or per-batch stats.
        buffers = dict(model[1].named_buffers())
        running_stats = {
            "running_mean": np.linspace(-0.35, 0.4, 5, dtype=np.float32),
            "running_var": np.linspace(0.4, 1.8, 5, dtype=np.float32),
        }
        with dc.no_grad(), torch.no_grad():
            for name, values in running_stats.items():
                buffers[name][...] = values
                getattr(reference[1], name).copy_(torch.from_numpy(values.copy()))
        model.eval()
        reference.eval()
        inputs = rng.normal(size=(3, 6)).astype(np.float32)

    for layer, ref_layer in zip(model, reference, strict=True):
        copy_parameters(layer, ref_layer, rng)

    labels = np.array([0, 3, 1], dtype=np.int64)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
    logits, ref_logits = model(x), reference(x_ref)
    loss = nn.CrossEntropyLoss()(logits, dc.tensor(labels.copy()))
    ref_loss = torch.nn.CrossEntropyLoss()(ref_logits, torch.tensor(labels.copy(), device="cpu"))
    assert_ref(logits.data, ref_logits, "logits", fused=True)
    assert_ref(loss.data, ref_loss, "loss", fused=True)

    loss.backward()
    ref_loss.backward()
    assert_ref(x.grad, x_ref.grad, "model input gradient", fused=True)
    assert len(list(model.parameters())) == len(list(reference.parameters()))
    for index, (layer, ref_layer) in enumerate(zip(model, reference, strict=True)):
        ref_params = dict(ref_layer.named_parameters())
        for name, param in layer.named_parameters():
            assert_ref(
                param.grad, ref_params[name].grad, f"layer {index} {name} gradient", fused=True
            )
