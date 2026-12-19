"""Datasets, loaders, MNIST and synthetic data: ``from diffcore import data`` (D22, D23)."""

from diffcore.data import synthetic
from diffcore.data.dataloader import DataLoader
from diffcore.data.dataset import Dataset, TensorDataset
from diffcore.data.mnist import load_mnist

__all__ = ["Dataset", "TensorDataset", "DataLoader", "load_mnist", "synthetic"]
