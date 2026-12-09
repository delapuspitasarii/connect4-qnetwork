import torch
import torch.nn as nn


class ShallowQNetwork(nn.Module):
    """
    Vanilla Q-Network (Non-Deep) menggunakan arsitektur Shallow MLP.
    Input (B, 2, 6, 7) -> flatten 84 fitur -> 2 atau 3 hidden layer -> 7 Q-values terikat [-1, 1].
    """

    def __init__(self, hidden_layers: int = 2, hidden_dim: int = 128, num_actions: int = 7):
        super().__init__()
        if hidden_layers not in (2, 3):
            raise ValueError("hidden_layers harus 2 atau 3 sesuai batasan arsitektur.")

        layers = [
            nn.Flatten(),
            nn.Linear(2 * 6 * 7, hidden_dim),
            nn.ReLU(),
        ]

        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_dim, num_actions))
        layers.append(nn.Tanh())  # Menjaga Q-value tetap terikat di [-1, 1] tanpa Target Network
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def build_q_network(hidden_layers: int = 2, hidden_dim: int = 128) -> nn.Module:
    return ShallowQNetwork(hidden_layers=hidden_layers, hidden_dim=hidden_dim)