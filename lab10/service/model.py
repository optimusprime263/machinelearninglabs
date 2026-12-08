"""The final model: the pruned Lab 7 CNN (structured pruning, 50 % of the conv filters removed)."""
from pathlib import Path

import torch
from torch import nn

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
ARCH = (16, 32, 320)


class CNN(nn.Module):
    """conv(1->c1) -> pool -> conv(c1->c2) -> pool -> linear(c2*7*7 -> hidden) -> linear(hidden -> 10).
    The same class as lab08/src/models.py, so the Lab 7 weights load directly."""

    def __init__(self, c1, c2, hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def load_model(path: Path) -> CNN:
    model = CNN(*ARCH)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()
