"""Neural-network building blocks: ``from diffcore import nn`` (D15-D19)."""

from diffcore.nn import init
from diffcore.nn.activations import LeakyReLU, LogSoftmax, ReLU, Sigmoid, Softmax, Tanh
from diffcore.nn.conv import AvgPool2d, Conv2d, MaxPool2d
from diffcore.nn.layers import Dropout, Flatten, Linear
from diffcore.nn.losses import (
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    L1Loss,
    MSELoss,
    NLLLoss,
)
from diffcore.nn.module import Module, ModuleList, Parameter, Sequential
from diffcore.nn.norm import BatchNorm1d, LayerNorm

__all__ = [
    "init",
    "Module",
    "Parameter",
    "Sequential",
    "ModuleList",
    "Linear",
    "Dropout",
    "Flatten",
    "BatchNorm1d",
    "LayerNorm",
    "Conv2d",
    "MaxPool2d",
    "AvgPool2d",
    "ReLU",
    "LeakyReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "LogSoftmax",
    "MSELoss",
    "L1Loss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "NLLLoss",
]
