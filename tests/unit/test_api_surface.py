"""Frozen public API contract (contracts-v1).

Every public name, its parameters (names, kinds, defaults), annotations and docstring are checked
here so parallel lanes cannot drift from the contract. Changing an entry in EXPECTED is an API
change: it needs a recorded decision in docs/DESIGN_DECISIONS.md.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn, optim

# Modules whose public names are frozen; None means "everything in __all__".
MODULES: dict[str, list[str] | None] = {
    "diffcore": None,
    "diffcore.autograd": ["Context", "Function", "backward"],
    "diffcore.nn": None,
    "diffcore.nn.init": None,
    "diffcore.optim": None,
    "diffcore.optim.lr_scheduler": None,
    "diffcore.data": None,
    "diffcore.data.synthetic": None,
    "diffcore.functional": None,
    "diffcore.testing": None,
    "diffcore.serialization": None,
    "diffcore.viz": None,
    "diffcore.training": None,
    "diffcore.metrics": None,
    "diffcore.random": None,
    "diffcore._broadcast": ["unbroadcast"],
}
CHECKED_DUNDERS = {
    "__init__",
    "__call__",
    "__getitem__",
    "__len__",
    "__iter__",
    "__setattr__",
    "__bool__",
}


def format_signature(obj: Callable[..., Any]) -> str:
    """Signature without annotations: names, kinds and default values."""
    parts: list[str] = []
    star = False
    for p in inspect.signature(obj).parameters.values():
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        if p.kind is p.VAR_POSITIONAL:
            parts.append("*" + p.name)
            star = True
            continue
        if p.kind is p.VAR_KEYWORD:
            parts.append("**" + p.name)
            continue
        text = p.name
        if p.default is not p.empty:
            text += "=" + repr(p.default)
        parts.append(text)
    return "(" + ", ".join(parts) + ")"


def walk_api() -> dict[str, tuple[str, Any]]:
    """Map every frozen dotted name to (formatted signature or 'property', object)."""
    found: dict[str, tuple[str, Any]] = {}
    for module_name, names in MODULES.items():
        module = importlib.import_module(module_name)
        for name in names or module.__all__:
            obj = getattr(module, name)
            key = f"{module_name}.{name}"
            if inspect.ismodule(obj) or not callable(obj):
                continue
            if inspect.isclass(obj) and issubclass(obj, BaseException):
                continue
            found[key] = (format_signature(obj), obj)
            if not inspect.isclass(obj):
                continue
            for attr, value in obj.__dict__.items():
                if attr.startswith("_") and attr not in CHECKED_DUNDERS:
                    continue
                if isinstance(value, staticmethod | classmethod):
                    value = value.__func__
                if isinstance(value, property):
                    found[f"{key}.{attr}"] = ("property", value)
                elif inspect.isfunction(value):
                    found[f"{key}.{attr}"] = (format_signature(value), value)
    return found


API = walk_api()

EXPECTED: dict[str, str] = {
    "diffcore.Tensor": "(data, dtype=None, requires_grad=False)",
    "diffcore.Tensor.__init__": "(self, data, dtype=None, requires_grad=False)",
    "diffcore.Tensor.requires_grad": "property",
    "diffcore.Tensor.shape": "property",
    "diffcore.Tensor.ndim": "property",
    "diffcore.Tensor.dtype": "property",
    "diffcore.Tensor.size": "property",
    "diffcore.Tensor.is_leaf": "property",
    "diffcore.Tensor.T": "property",
    "diffcore.Tensor.numpy": "(self)",
    "diffcore.Tensor.item": "(self)",
    "diffcore.Tensor.detach": "(self)",
    "diffcore.Tensor.clone": "(self)",
    "diffcore.Tensor.retain_grad": "(self)",
    "diffcore.Tensor.backward": "(self, gradient=None, retain_graph=False)",
    "diffcore.Tensor.__len__": "(self)",
    "diffcore.Tensor.__bool__": "(self)",
    "diffcore.Tensor.__getitem__": "(self, index)",
    "diffcore.Tensor.pow": "(self, exponent)",
    "diffcore.Tensor.exp": "(self)",
    "diffcore.Tensor.log": "(self)",
    "diffcore.Tensor.sqrt": "(self)",
    "diffcore.Tensor.abs": "(self)",
    "diffcore.Tensor.clip": "(self, min=None, max=None)",
    "diffcore.Tensor.clamp": "(self, min=None, max=None)",
    "diffcore.Tensor.maximum": "(self, other)",
    "diffcore.Tensor.minimum": "(self, other)",
    "diffcore.Tensor.sum": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.mean": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.max": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.min": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.var": "(self, axis=None, correction=1, keepdims=False)",
    "diffcore.Tensor.std": "(self, axis=None, correction=1, keepdims=False)",
    "diffcore.Tensor.logsumexp": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.argmax": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.argmin": "(self, axis=None, keepdims=False)",
    "diffcore.Tensor.matmul": "(self, other)",
    "diffcore.Tensor.dot": "(self, other)",
    "diffcore.Tensor.reshape": "(self, *shape)",
    "diffcore.Tensor.view": "(self, *shape)",
    "diffcore.Tensor.transpose": "(self, *axes)",
    "diffcore.Tensor.swapaxes": "(self, axis1, axis2)",
    "diffcore.Tensor.flatten": "(self, start_dim=0, end_dim=-1)",
    "diffcore.Tensor.squeeze": "(self, axis=None)",
    "diffcore.Tensor.unsqueeze": "(self, axis)",
    "diffcore.Tensor.expand": "(self, *shape)",
    "diffcore.Tensor.broadcast_to": "(self, shape)",
    "diffcore.Tensor.split": "(self, split_size_or_sections, axis=0)",
    "diffcore.Tensor.relu": "(self)",
    "diffcore.Tensor.sigmoid": "(self)",
    "diffcore.Tensor.tanh": "(self)",
    "diffcore.Tensor.softmax": "(self, axis=-1)",
    "diffcore.Tensor.log_softmax": "(self, axis=-1)",
    "diffcore.tensor": "(data, dtype=None, requires_grad=False)",
    "diffcore.zeros": "(*shape, dtype=None, requires_grad=False)",
    "diffcore.ones": "(*shape, dtype=None, requires_grad=False)",
    "diffcore.full": "(shape, fill_value, dtype=None, requires_grad=False)",
    "diffcore.zeros_like": "(input, dtype=None, requires_grad=False)",
    "diffcore.ones_like": "(input, dtype=None, requires_grad=False)",
    "diffcore.arange": "(start, end=None, step=1, dtype=None, requires_grad=False)",
    "diffcore.eye": "(n, m=None, dtype=None, requires_grad=False)",
    "diffcore.rand": "(*shape, dtype=None, requires_grad=False, generator=None)",
    "diffcore.randn": "(*shape, dtype=None, requires_grad=False, generator=None)",
    "diffcore.randint": "(low, high=None, size=(), *, dtype=None, generator=None)",
    "diffcore.from_numpy": "(array)",
    "diffcore.no_grad": "()",
    "diffcore.no_grad.__init__": "(self)",
    "diffcore.enable_grad": "()",
    "diffcore.enable_grad.__init__": "(self)",
    "diffcore.set_grad_enabled": "(mode)",
    "diffcore.set_grad_enabled.__init__": "(self, mode)",
    "diffcore.set_grad_enabled.__call__": "(self, func)",
    "diffcore.is_grad_enabled": "()",
    "diffcore.manual_seed": "(seed)",
    "diffcore.add": "(a, b)",
    "diffcore.sub": "(a, b)",
    "diffcore.mul": "(a, b)",
    "diffcore.div": "(a, b)",
    "diffcore.neg": "(a)",
    "diffcore.pow": "(a, b)",
    "diffcore.exp": "(a)",
    "diffcore.log": "(a)",
    "diffcore.sqrt": "(a)",
    "diffcore.abs": "(a)",
    "diffcore.clip": "(a, min=None, max=None)",
    "diffcore.clamp": "(a, min=None, max=None)",
    "diffcore.maximum": "(a, b)",
    "diffcore.minimum": "(a, b)",
    "diffcore.where": "(condition, a, b)",
    "diffcore.sum": "(x, axis=None, keepdims=False)",
    "diffcore.mean": "(x, axis=None, keepdims=False)",
    "diffcore.max": "(x, axis=None, keepdims=False)",
    "diffcore.min": "(x, axis=None, keepdims=False)",
    "diffcore.var": "(x, axis=None, correction=1, keepdims=False)",
    "diffcore.std": "(x, axis=None, correction=1, keepdims=False)",
    "diffcore.logsumexp": "(x, axis=None, keepdims=False)",
    "diffcore.argmax": "(x, axis=None, keepdims=False)",
    "diffcore.argmin": "(x, axis=None, keepdims=False)",
    "diffcore.matmul": "(a, b)",
    "diffcore.dot": "(a, b)",
    "diffcore.reshape": "(x, shape)",
    "diffcore.transpose": "(x, axes=None)",
    "diffcore.swapaxes": "(x, axis1, axis2)",
    "diffcore.flatten": "(x, start_dim=0, end_dim=-1)",
    "diffcore.squeeze": "(x, axis=None)",
    "diffcore.unsqueeze": "(x, axis)",
    "diffcore.broadcast_to": "(x, shape)",
    "diffcore.cat": "(tensors, axis=0)",
    "diffcore.concatenate": "(tensors, axis=0)",
    "diffcore.stack": "(tensors, axis=0)",
    "diffcore.split": "(x, split_size_or_sections, axis=0)",
    "diffcore.relu": "(x)",
    "diffcore.sigmoid": "(x)",
    "diffcore.tanh": "(x)",
    "diffcore.softmax": "(x, axis=-1)",
    "diffcore.log_softmax": "(x, axis=-1)",
    "diffcore.save": "(state_dict, path, *, kind='module')",
    "diffcore.load": "(path)",
    "diffcore.autograd.Context": "()",
    "diffcore.autograd.Context.__init__": "(self)",
    "diffcore.autograd.Context.save_for_backward": "(self, *arrays)",
    "diffcore.autograd.Context.saved_tensors": "property",
    "diffcore.autograd.Context.freed": "property",
    "diffcore.autograd.Context.free": "(self)",
    "diffcore.autograd.Function": "()",
    "diffcore.autograd.Function.__init__": "(self)",
    "diffcore.autograd.Function.name": "property",
    "diffcore.autograd.Function.parents": "property",
    "diffcore.autograd.Function.forward": "(ctx, *args, **params)",
    "diffcore.autograd.Function.backward": "(ctx, grad_out)",
    "diffcore.autograd.Function.apply": "(cls, *args, **params)",
    "diffcore.autograd.backward": "(root, gradient=None, retain_graph=False)",
    "diffcore.nn.Module": "()",
    "diffcore.nn.Module.__init__": "(self)",
    "diffcore.nn.Module.__setattr__": "(self, name, value)",
    "diffcore.nn.Module.forward": "(self, *args, **kwargs)",
    "diffcore.nn.Module.__call__": "(self, *args, **kwargs)",
    "diffcore.nn.Module.register_buffer": "(self, name, tensor)",
    "diffcore.nn.Module.parameters": "(self)",
    "diffcore.nn.Module.named_parameters": "(self, prefix='')",
    "diffcore.nn.Module.buffers": "(self)",
    "diffcore.nn.Module.named_buffers": "(self, prefix='')",
    "diffcore.nn.Module.children": "(self)",
    "diffcore.nn.Module.modules": "(self)",
    "diffcore.nn.Module.train": "(self, mode=True)",
    "diffcore.nn.Module.eval": "(self)",
    "diffcore.nn.Module.zero_grad": "(self)",
    "diffcore.nn.Module.state_dict": "(self)",
    "diffcore.nn.Module.load_state_dict": "(self, state_dict, strict=True)",
    "diffcore.nn.Module.num_parameters": "(self)",
    "diffcore.nn.Module.save": "(self, path)",
    "diffcore.nn.Module.load": "(self, path, strict=True)",
    "diffcore.nn.Parameter": "(data)",
    "diffcore.nn.Parameter.__init__": "(self, data)",
    "diffcore.nn.Sequential": "(*modules)",
    "diffcore.nn.Sequential.__init__": "(self, *modules)",
    "diffcore.nn.Sequential.forward": "(self, x)",
    "diffcore.nn.Sequential.__getitem__": "(self, index)",
    "diffcore.nn.Sequential.__len__": "(self)",
    "diffcore.nn.Sequential.__iter__": "(self)",
    "diffcore.nn.ModuleList": "(modules=None)",
    "diffcore.nn.ModuleList.__init__": "(self, modules=None)",
    "diffcore.nn.ModuleList.append": "(self, module)",
    "diffcore.nn.ModuleList.__getitem__": "(self, index)",
    "diffcore.nn.ModuleList.__len__": "(self)",
    "diffcore.nn.ModuleList.__iter__": "(self)",
    "diffcore.nn.Linear": "(in_features, out_features, bias=True)",
    "diffcore.nn.Linear.__init__": "(self, in_features, out_features, bias=True)",
    "diffcore.nn.Linear.forward": "(self, x)",
    "diffcore.nn.Dropout": "(p=0.5)",
    "diffcore.nn.Dropout.__init__": "(self, p=0.5)",
    "diffcore.nn.Dropout.forward": "(self, x)",
    "diffcore.nn.Flatten": "(start_dim=1, end_dim=-1)",
    "diffcore.nn.Flatten.__init__": "(self, start_dim=1, end_dim=-1)",
    "diffcore.nn.Flatten.forward": "(self, x)",
    "diffcore.nn.BatchNorm1d": "(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)",
    "diffcore.nn.BatchNorm1d.__init__": "(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)",
    "diffcore.nn.BatchNorm1d.forward": "(self, x)",
    "diffcore.nn.LayerNorm": "(normalized_shape, eps=1e-05, elementwise_affine=True)",
    "diffcore.nn.LayerNorm.__init__": "(self, normalized_shape, eps=1e-05, elementwise_affine=True)",
    "diffcore.nn.LayerNorm.forward": "(self, x)",
    "diffcore.nn.Conv2d": "(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1, groups=1)",
    "diffcore.nn.Conv2d.__init__": "(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1, groups=1)",
    "diffcore.nn.Conv2d.forward": "(self, x)",
    "diffcore.nn.MaxPool2d": "(kernel_size, stride=None, padding=0)",
    "diffcore.nn.MaxPool2d.__init__": "(self, kernel_size, stride=None, padding=0)",
    "diffcore.nn.MaxPool2d.forward": "(self, x)",
    "diffcore.nn.AvgPool2d": "(kernel_size, stride=None, padding=0)",
    "diffcore.nn.AvgPool2d.__init__": "(self, kernel_size, stride=None, padding=0)",
    "diffcore.nn.AvgPool2d.forward": "(self, x)",
    "diffcore.nn.ReLU": "()",
    "diffcore.nn.ReLU.__init__": "(self)",
    "diffcore.nn.ReLU.forward": "(self, x)",
    "diffcore.nn.LeakyReLU": "(negative_slope=0.01)",
    "diffcore.nn.LeakyReLU.__init__": "(self, negative_slope=0.01)",
    "diffcore.nn.LeakyReLU.forward": "(self, x)",
    "diffcore.nn.Sigmoid": "()",
    "diffcore.nn.Sigmoid.__init__": "(self)",
    "diffcore.nn.Sigmoid.forward": "(self, x)",
    "diffcore.nn.Tanh": "()",
    "diffcore.nn.Tanh.__init__": "(self)",
    "diffcore.nn.Tanh.forward": "(self, x)",
    "diffcore.nn.Softmax": "(dim)",
    "diffcore.nn.Softmax.__init__": "(self, dim)",
    "diffcore.nn.Softmax.forward": "(self, x)",
    "diffcore.nn.LogSoftmax": "(dim)",
    "diffcore.nn.LogSoftmax.__init__": "(self, dim)",
    "diffcore.nn.LogSoftmax.forward": "(self, x)",
    "diffcore.nn.MSELoss": "(reduction='mean')",
    "diffcore.nn.MSELoss.__init__": "(self, reduction='mean')",
    "diffcore.nn.MSELoss.forward": "(self, input, target)",
    "diffcore.nn.L1Loss": "(reduction='mean')",
    "diffcore.nn.L1Loss.__init__": "(self, reduction='mean')",
    "diffcore.nn.L1Loss.forward": "(self, input, target)",
    "diffcore.nn.BCELoss": "(reduction='mean')",
    "diffcore.nn.BCELoss.__init__": "(self, reduction='mean')",
    "diffcore.nn.BCELoss.forward": "(self, input, target)",
    "diffcore.nn.BCEWithLogitsLoss": "(reduction='mean', pos_weight=None)",
    "diffcore.nn.BCEWithLogitsLoss.__init__": "(self, reduction='mean', pos_weight=None)",
    "diffcore.nn.BCEWithLogitsLoss.forward": "(self, input, target)",
    "diffcore.nn.CrossEntropyLoss": "(weight=None, reduction='mean')",
    "diffcore.nn.CrossEntropyLoss.__init__": "(self, weight=None, reduction='mean')",
    "diffcore.nn.CrossEntropyLoss.forward": "(self, input, target)",
    "diffcore.nn.NLLLoss": "(weight=None, reduction='mean')",
    "diffcore.nn.NLLLoss.__init__": "(self, weight=None, reduction='mean')",
    "diffcore.nn.NLLLoss.forward": "(self, input, target)",
    "diffcore.nn.init.calculate_gain": "(nonlinearity, param=None)",
    "diffcore.nn.init.uniform_": "(tensor, a=0.0, b=1.0, generator=None)",
    "diffcore.nn.init.normal_": "(tensor, mean=0.0, std=1.0, generator=None)",
    "diffcore.nn.init.constant_": "(tensor, val)",
    "diffcore.nn.init.zeros_": "(tensor)",
    "diffcore.nn.init.ones_": "(tensor)",
    "diffcore.nn.init.xavier_uniform_": "(tensor, gain=1.0, generator=None)",
    "diffcore.nn.init.xavier_normal_": "(tensor, gain=1.0, generator=None)",
    "diffcore.nn.init.kaiming_uniform_": "(tensor, a=0.0, mode='fan_in', nonlinearity='leaky_relu', generator=None)",
    "diffcore.nn.init.kaiming_normal_": "(tensor, a=0.0, mode='fan_in', nonlinearity='leaky_relu', generator=None)",
    "diffcore.optim.Optimizer": "(params, defaults)",
    "diffcore.optim.Optimizer.__init__": "(self, params, defaults)",
    "diffcore.optim.Optimizer.zero_grad": "(self, set_to_none=True)",
    "diffcore.optim.Optimizer.step": "(self)",
    "diffcore.optim.Optimizer.state_dict": "(self)",
    "diffcore.optim.Optimizer.load_state_dict": "(self, state_dict)",
    "diffcore.optim.SGD": "(params, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False)",
    "diffcore.optim.SGD.__init__": "(self, params, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False)",
    "diffcore.optim.SGD.step": "(self)",
    "diffcore.optim.Adam": "(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)",
    "diffcore.optim.Adam.__init__": "(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)",
    "diffcore.optim.Adam.step": "(self)",
    "diffcore.optim.AdamW": "(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01)",
    "diffcore.optim.AdamW.__init__": "(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01)",
    "diffcore.optim.AdamW.step": "(self)",
    "diffcore.optim.lr_scheduler.LRScheduler": "(optimizer, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.LRScheduler.__init__": "(self, optimizer, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.LRScheduler.step": "(self)",
    "diffcore.optim.lr_scheduler.LRScheduler.get_last_lr": "(self)",
    "diffcore.optim.lr_scheduler.LRScheduler.state_dict": "(self)",
    "diffcore.optim.lr_scheduler.LRScheduler.load_state_dict": "(self, state_dict)",
    "diffcore.optim.lr_scheduler.StepLR": "(optimizer, step_size, gamma=0.1, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.StepLR.__init__": "(self, optimizer, step_size, gamma=0.1, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.ExponentialLR": "(optimizer, gamma, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.ExponentialLR.__init__": "(self, optimizer, gamma, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.CosineAnnealingLR": "(optimizer, T_max, eta_min=0.0, last_epoch=-1)",
    "diffcore.optim.lr_scheduler.CosineAnnealingLR.__init__": "(self, optimizer, T_max, eta_min=0.0, last_epoch=-1)",
    "diffcore.data.Dataset": "()",
    "diffcore.data.Dataset.__len__": "(self)",
    "diffcore.data.Dataset.__getitem__": "(self, index)",
    "diffcore.data.TensorDataset": "(*tensors)",
    "diffcore.data.TensorDataset.__init__": "(self, *tensors)",
    "diffcore.data.TensorDataset.__len__": "(self)",
    "diffcore.data.TensorDataset.__getitem__": "(self, index)",
    "diffcore.data.DataLoader": "(dataset, batch_size=1, shuffle=False, drop_last=False, seed=None, transform=None)",
    "diffcore.data.DataLoader.__init__": "(self, dataset, batch_size=1, shuffle=False, drop_last=False, seed=None, transform=None)",
    "diffcore.data.DataLoader.__iter__": "(self)",
    "diffcore.data.DataLoader.__len__": "(self)",
    "diffcore.data.load_mnist": "(split='train', root=None, normalize=True, flatten=True, download=True)",
    "diffcore.data.synthetic.make_regression": "(n_samples=200, weights=(3.0, -2.0), bias=0.5, noise=0.1, seed=0)",
    "diffcore.data.synthetic.make_blobs": "(n_samples=200, centers=2, std=1.0, seed=0)",
    "diffcore.data.synthetic.make_xor": "()",
    "diffcore.data.synthetic.make_spirals": "(n_samples=300, n_classes=3, noise=0.2, seed=0)",
    "diffcore.data.synthetic.make_fake_digits": "(n_samples=1000, seed=0)",
    "diffcore.functional.relu": "(x)",
    "diffcore.functional.leaky_relu": "(x, negative_slope=0.01)",
    "diffcore.functional.sigmoid": "(x)",
    "diffcore.functional.tanh": "(x)",
    "diffcore.functional.softmax": "(x, axis=-1)",
    "diffcore.functional.log_softmax": "(x, axis=-1)",
    "diffcore.functional.logsumexp": "(x, axis=None, keepdims=False)",
    "diffcore.functional.dropout": "(x, p=0.5, training=True, generator=None)",
    "diffcore.functional.linear": "(x, weight, bias=None)",
    "diffcore.functional.conv2d": "(x, weight, bias=None, stride=1, padding=0)",
    "diffcore.functional.max_pool2d": "(x, kernel_size, stride=None, padding=0)",
    "diffcore.functional.avg_pool2d": "(x, kernel_size, stride=None, padding=0)",
    "diffcore.functional.flatten": "(x, start_dim=0, end_dim=-1)",
    "diffcore.functional.batch_norm": "(x, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-05)",
    "diffcore.functional.layer_norm": "(x, normalized_shape, weight=None, bias=None, eps=1e-05)",
    "diffcore.functional.mse_loss": "(input, target, reduction='mean')",
    "diffcore.functional.l1_loss": "(input, target, reduction='mean')",
    "diffcore.functional.binary_cross_entropy": "(input, target, reduction='mean')",
    "diffcore.functional.binary_cross_entropy_with_logits": "(input, target, reduction='mean', pos_weight=None)",
    "diffcore.functional.cross_entropy": "(input, target, weight=None, reduction='mean')",
    "diffcore.functional.nll_loss": "(input, target, weight=None, reduction='mean')",
    "diffcore.testing.GradcheckResult": "(passed, max_abs_error, max_rel_error, worst=<factory>)",
    "diffcore.testing.GradcheckResult.__bool__": "(self)",
    "diffcore.testing.GradcheckResult.report": "(self)",
    "diffcore.testing.GradcheckResult.__init__": "(self, passed, max_abs_error, max_rel_error, worst=<factory>)",
    "diffcore.testing.gradcheck": "(fn, inputs, eps=1e-06, atol=1e-06, rtol=0.0001, raise_exception=True)",
    "diffcore.testing.assert_close": "(actual, expected, *, rtol, atol, check_dtype=True)",
    "diffcore.serialization.save": "(state_dict, path, *, kind='module')",
    "diffcore.serialization.load": "(path)",
    "diffcore.viz.to_dot": "(tensor, show_data=False, show_grad=True, max_elems=6)",
    "diffcore.viz.render": "(tensor, path, format='svg', show_data=False, show_grad=True, max_elems=6)",
    "diffcore.training.History": "(train_loss=<factory>, val_loss=<factory>, metrics=<factory>, epoch_time=<factory>)",
    "diffcore.training.History.__init__": "(self, train_loss=<factory>, val_loss=<factory>, metrics=<factory>, epoch_time=<factory>)",
    "diffcore.training.fit": "(model, train_loader, loss_fn, optimizer, epochs, val_loader=None, metrics=(), scheduler=None, log_every=None)",
    "diffcore.training.evaluate": "(model, loader, loss_fn, metrics=())",
    "diffcore.training.run_record": "(path, *, model, hyperparameters, seed, init_scheme=None, history=None, extra=None)",
    "diffcore.metrics.accuracy": "(output, target)",
    "diffcore.metrics.confusion_matrix": "(preds, target, num_classes=None)",
    "diffcore.metrics.mse": "(output, target)",
    "diffcore.metrics.mae": "(output, target)",
    "diffcore.metrics.r2": "(output, target)",
    "diffcore.random.manual_seed": "(seed)",
    "diffcore.random.get_generator": "()",
    "diffcore._broadcast.unbroadcast": "(grad, shape)",
}


def test_no_unlisted_or_missing_public_names() -> None:
    assert sorted(set(API) - set(EXPECTED)) == [], "public names missing from the contract"
    assert sorted(set(EXPECTED) - set(API)) == [], "contract names missing from the package"


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_signature_matches_contract(name: str) -> None:
    assert name in API, f"{name} is missing"
    assert API[name][0] == EXPECTED[name]


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_annotations_and_docstrings(name: str) -> None:
    kind, obj = API[name]
    attr = name.rsplit(".", 1)[-1]
    if kind == "property":
        assert inspect.getdoc(obj), f"{name} needs a docstring"
        assert "return" in obj.fget.__annotations__, f"{name} needs a return annotation"
        return
    if inspect.isclass(obj):
        assert inspect.getdoc(obj), f"{name} needs a docstring"
        return
    if not attr.startswith("__"):
        assert inspect.getdoc(obj), f"{name} needs a docstring"
    hints = obj.__annotations__
    for param in inspect.signature(obj).parameters.values():
        if param.name in ("self", "cls"):
            continue
        assert param.name in hints, f"{name}: parameter {param.name!r} needs an annotation"
    assert "return" in hints, f"{name} needs a return annotation"


def test_tensor_protocol_methods_exist() -> None:
    for method in (
        "__add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ __truediv__ __rtruediv__ __pow__ "
        "__rpow__ __matmul__ __rmatmul__ __neg__ __lt__ __le__ __gt__ __ge__ __eq__ __ne__ "
        "__iadd__ __isub__ __imul__ __itruediv__ __ipow__ __imatmul__ __hash__ __repr__"
    ).split():
        assert method in dc.Tensor.__dict__, method
    assert dc.Tensor.__array_priority__ == 1000


def test_version_and_dtype_aliases() -> None:
    from importlib.metadata import version

    assert dc.__version__ == "0.1.0" == version("diffcore")
    assert (dc.float32, dc.float64, dc.int32, dc.int64, dc.bool) == tuple(
        np.dtype(t) for t in (np.float32, np.float64, np.int32, np.int64, np.bool_)
    )


def _t() -> dc.Tensor:
    return dc.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)


# Each stub is called with plausible arguments and must raise the step-2/3 marker.
STUB_CALLS: dict[str, Callable[[], Any]] = {
    "sqrt": lambda: _t().sqrt(),
    "abs": lambda: dc.abs(_t()),
    "clip": lambda: _t().clip(0.0, 1.0),
    "clamp": lambda: dc.clamp(_t(), 0.0, 1.0),
    "maximum": lambda: dc.maximum(_t(), _t()),
    "minimum": lambda: _t().minimum(_t()),
    "where": lambda: dc.where(_t() > 1, _t(), _t()),
    "max": lambda: _t().max(),
    "min": lambda: dc.min(_t(), 0),
    "var": lambda: _t().var(),
    "std": lambda: dc.std(_t()),
    "logsumexp": lambda: F.logsumexp(_t(), 1),
    "argmax": lambda: _t().argmax(axis=1),
    "argmin": lambda: dc.argmin(_t()),
    "dot": lambda: dc.dot(dc.ones(2), dc.ones(2)),
    "swapaxes": lambda: _t().swapaxes(0, 1),
    "flatten": lambda: _t().flatten(),
    "squeeze": lambda: dc.squeeze(_t()),
    "unsqueeze": lambda: _t().unsqueeze(0),
    "broadcast_to": lambda: _t().expand(3, 2, 2),
    "cat": lambda: dc.cat([_t(), _t()]),
    "concatenate": lambda: dc.concatenate([_t(), _t()]),
    "stack": lambda: dc.stack([_t(), _t()]),
    "split": lambda: _t().split(1),
    "getitem": lambda: _t()[0],
    "sigmoid": lambda: _t().sigmoid(),
    "tanh": lambda: dc.tanh(_t()),
    "softmax": lambda: F.softmax(_t()),
    "log_softmax": lambda: _t().log_softmax(),
    "leaky_relu": lambda: F.leaky_relu(_t()),
    "dropout": lambda: F.dropout(_t()),
    "linear": lambda: F.linear(_t(), _t()),
    "conv2d": lambda: F.conv2d(dc.ones(1, 1, 3, 3), dc.ones(1, 1, 2, 2)),
    "max_pool2d": lambda: F.max_pool2d(dc.ones(1, 1, 2, 2), 2),
    "avg_pool2d": lambda: F.avg_pool2d(dc.ones(1, 1, 2, 2), 2),
    "batch_norm": lambda: F.batch_norm(_t(), None, None, training=True),
    "layer_norm": lambda: F.layer_norm(_t(), 2),
    "mse_loss": lambda: F.mse_loss(_t(), _t()),
    "l1_loss": lambda: F.l1_loss(_t(), _t()),
    "binary_cross_entropy": lambda: F.binary_cross_entropy(_t(), _t()),
    "binary_cross_entropy_with_logits": lambda: F.binary_cross_entropy_with_logits(_t(), _t()),
    "cross_entropy": lambda: F.cross_entropy(_t(), dc.tensor([0, 1])),
    "nll_loss": lambda: F.nll_loss(_t(), dc.tensor([0, 1])),
    "Parameter": lambda: nn.Parameter(np.ones(2)),
    "Module": lambda: nn.Module(),
    "Sequential": lambda: nn.Sequential(),
    "ModuleList": lambda: nn.ModuleList(),
    "Linear": lambda: nn.Linear(2, 3),
    "Dropout": lambda: nn.Dropout(),
    "Flatten": lambda: nn.Flatten(),
    "BatchNorm1d": lambda: nn.BatchNorm1d(2),
    "LayerNorm": lambda: nn.LayerNorm(2),
    "Conv2d": lambda: nn.Conv2d(1, 1, 3),
    "MaxPool2d": lambda: nn.MaxPool2d(2),
    "AvgPool2d": lambda: nn.AvgPool2d(2),
    "ReLU": lambda: nn.ReLU(),
    "LeakyReLU": lambda: nn.LeakyReLU(),
    "Sigmoid": lambda: nn.Sigmoid(),
    "Tanh": lambda: nn.Tanh(),
    "Softmax": lambda: nn.Softmax(1),
    "LogSoftmax": lambda: nn.LogSoftmax(1),
    "MSELoss": lambda: nn.MSELoss(),
    "L1Loss": lambda: nn.L1Loss(),
    "BCELoss": lambda: nn.BCELoss(),
    "BCEWithLogitsLoss": lambda: nn.BCEWithLogitsLoss(),
    "CrossEntropyLoss": lambda: nn.CrossEntropyLoss(),
    "NLLLoss": lambda: nn.NLLLoss(),
    "calculate_gain": lambda: nn.init.calculate_gain("relu"),
    "uniform_": lambda: nn.init.uniform_(_t()),
    "normal_": lambda: nn.init.normal_(_t()),
    "constant_": lambda: nn.init.constant_(_t(), 1.0),
    "zeros_": lambda: nn.init.zeros_(_t()),
    "ones_": lambda: nn.init.ones_(_t()),
    "xavier_uniform_": lambda: nn.init.xavier_uniform_(_t()),
    "xavier_normal_": lambda: nn.init.xavier_normal_(_t()),
    "kaiming_uniform_": lambda: nn.init.kaiming_uniform_(_t()),
    "kaiming_normal_": lambda: nn.init.kaiming_normal_(_t()),
    "Optimizer": lambda: optim.Optimizer([_t()], {}),
    "SGD": lambda: optim.SGD([_t()], lr=0.1),
    "Adam": lambda: optim.Adam([_t()]),
    "AdamW": lambda: optim.AdamW([_t()]),
    "LRScheduler": lambda: optim.lr_scheduler.LRScheduler(None),  # type: ignore[arg-type]
    "StepLR": lambda: optim.lr_scheduler.StepLR(None, 1),  # type: ignore[arg-type]
    "ExponentialLR": lambda: optim.lr_scheduler.ExponentialLR(None, 0.9),  # type: ignore[arg-type]
    "CosineAnnealingLR": lambda: optim.lr_scheduler.CosineAnnealingLR(None, 10),  # type: ignore[arg-type]
    "TensorDataset": lambda: dc.data.TensorDataset(np.ones(2)),
    "Dataset.__len__": lambda: len(dc.data.Dataset()),
    "DataLoader": lambda: dc.data.DataLoader(dc.data.Dataset()),
    "load_mnist": lambda: dc.data.load_mnist("train", download=False),
    "make_regression": lambda: dc.data.synthetic.make_regression(),
    "make_blobs": lambda: dc.data.synthetic.make_blobs(),
    "make_xor": lambda: dc.data.synthetic.make_xor(),
    "make_spirals": lambda: dc.data.synthetic.make_spirals(),
    "make_fake_digits": lambda: dc.data.synthetic.make_fake_digits(),
    "save": lambda: dc.save({}, "unused.npz"),
    "load": lambda: dc.load("unused.npz"),
    "to_dot": lambda: dc.viz.to_dot(_t()),
    "render": lambda: dc.viz.render(_t(), "unused.svg"),
    "fit": lambda: dc.training.fit(None, None, None, None, 1),  # type: ignore[arg-type]
    "evaluate": lambda: dc.training.evaluate(None, None, None),  # type: ignore[arg-type]
    "run_record": lambda: dc.training.run_record(
        "unused.json",
        model=None,
        hyperparameters={},
        seed=0,  # type: ignore[arg-type]
    ),
    "accuracy": lambda: dc.metrics.accuracy(np.ones(2), np.ones(2)),
    "confusion_matrix": lambda: dc.metrics.confusion_matrix(np.ones(2), np.ones(2)),
    "mse": lambda: dc.metrics.mse(np.ones(2), np.ones(2)),
    "mae": lambda: dc.metrics.mae(np.ones(2), np.ones(2)),
    "r2": lambda: dc.metrics.r2(np.ones(2), np.ones(2)),
}


@pytest.mark.parametrize("name", sorted(STUB_CALLS))
def test_stub_raises_step_marker(name: str) -> None:
    with pytest.raises(NotImplementedError, match=r"implemented in step 2/3"):
        STUB_CALLS[name]()
