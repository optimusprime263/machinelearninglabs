"""The Lab 7 CNN, so the trained Lab 7 weights load directly."""
import torch
from torch import nn


class CNN(nn.Module):
    """conv(1->c1) -> pool -> conv(c1->c2) -> pool -> linear(c2*7*7 -> hidden) -> linear(hidden -> 10)"""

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


# name -> (architecture, file in data/lab07, Lab 7 test accuracy)
LAB7_MODELS = {
    "baseline": ((32, 64, 320), "baseline.pt"),
    "pruned": ((16, 32, 320), "structured_0.5.pt"),     # structured, 50 % of filters removed
    "distilled": ((16, 32, 64), "student_kd.pt"),       # student trained with the teacher
}
