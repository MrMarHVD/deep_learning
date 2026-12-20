"""MNIST loaders: 50k train / 10k validation (split from the official train set), plus the test set."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = "data"
NUM_VALIDATION = 10_000


def mnist_loaders(batch_size=128, seed=0, data_dir=DATA_DIR):
    """Images come out as float tensors (B, 1, 28, 28) in [0, 1], with integer labels."""
    transform = transforms.ToTensor()
    full_train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    train, validation = random_split(
        full_train, [len(full_train) - NUM_VALIDATION, NUM_VALIDATION], generator=generator
    )

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True)
    validation_loader = DataLoader(validation, batch_size=batch_size)
    test_loader = DataLoader(test, batch_size=batch_size)
    return train_loader, validation_loader, test_loader
