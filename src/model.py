import torch
import torch.nn as nn


class ConnectFourCNNQNet(nn.Module):
    """Arsitektur CNN Q-Network untuk papan Connect Four (2, 6, 7)."""

    def __init__(self, num_actions: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=2, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class ConnectFourMLPQNet(nn.Module):
    """Arsitektur ringan MLP Q-Network (pembanding tanpa konvolusi)."""

    def __init__(self, num_actions: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * 6 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)