"""CIFAR-10 data loaders."""

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

# Standard CIFAR-10 channel statistics.
_MEAN = (0.4914, 0.4822, 0.4465)
_STD = (0.2470, 0.2435, 0.2616)


def get_loaders(data_dir: str = "./data", batch_size: int = 128, num_workers: int = 2):
    """Return (train_loader, test_loader) for CIFAR-10."""
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(_MEAN, _STD),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(_MEAN, _STD),
    ])

    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=num_workers, pin_memory=False)
    return train_loader, test_loader
