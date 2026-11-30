"""Shared by train.py and predict.py: device, preprocessing and network."""
import torch
import torchvision.transforms as transforms
from torch import nn

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

BASE = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


def make_transform(mean: list[float], std: list[float]) -> transforms.Compose:
    """BASE + per-channel normalization with the given statistics."""
    return transforms.Compose([BASE, transforms.Normalize(mean, std)])


class LeafCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )                                    # 128 → 64 → 32 → 16 → 8
        self.classifier = nn.Sequential(
            nn.Flatten(),                    # [128, 8, 8] → 8192 valeurs
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
            nn.Linear(256, num_classes),     # un score par classe
        )

    def forward(self, x):
        return self.classifier(self.features(x))
