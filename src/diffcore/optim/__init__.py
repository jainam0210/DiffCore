"""Optimizers and learning-rate schedulers: ``from diffcore import optim`` (D20)."""

from diffcore.optim import lr_scheduler
from diffcore.optim.adam import Adam, AdamW
from diffcore.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, StepLR
from diffcore.optim.optimizer import Optimizer
from diffcore.optim.sgd import SGD

__all__ = [
    "Optimizer",
    "SGD",
    "Adam",
    "AdamW",
    "StepLR",
    "ExponentialLR",
    "CosineAnnealingLR",
    "lr_scheduler",
]
