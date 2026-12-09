import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import build_q_network


class QNetworkAgent:
    """
    Agen Vanilla Q-Network dengan pembaruan bobot Online TD(0) langsung
    (tanpa Replay Buffer maupun Target Network).
    """

    def __init__(
        self,
        hidden_layers: int = 2,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.96,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.99975,
        device: str | None = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        self.q_net = build_q_network(
            hidden_layers=hidden_layers, hidden_dim=hidden_dim
        ).to(self.device)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    def configure_schedule(self, total_episodes: int):
        """Menyesuaikan laju decay epsilon agar mencapai eps_end di ~85% masa training."""
        target_steps = max(1, int(total_episodes * 0.85))
        self.eps_decay = (self.eps_end / self.eps) ** (1.0 / target_steps)

    def select_action(
        self, obs: np.ndarray, action_mask: np.ndarray, eval_mode: bool = False
    ) -> int:
        legal_actions = np.flatnonzero(action_mask == 1)
        if len(legal_actions) == 0:
            return 0

        if not eval_mode and random.random() < self.eps:
            return int(random.choice(legal_actions))

        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(obs_t)
            q_values = q_values.masked_fill(~mask_t, -1e9)
            return int(torch.argmax(q_values, dim=1).item())

    def update_online(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> float:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_mask_t = torch.tensor(next_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        q_pred = self.q_net(obs_t)[0, action]

        with torch.no_grad():
            if done:
                q_target = torch.tensor(reward, dtype=torch.float32, device=self.device)
            else:
                next_q = self.q_net(next_obs_t)
                next_q = next_q.masked_fill(~next_mask_t, -1e9)
                max_next_q = next_q.max(dim=1).values.squeeze(0)
                q_target = (
                    torch.tensor(reward, dtype=torch.float32, device=self.device)
                    + self.gamma * max_next_q
                )

        loss = self.loss_fn(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return float(loss.item())

    def update_with_symmetry(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> float:
        """Memperbarui bobot dari state asli sekaligus cermin horizontal (kolom 0..6 <-> 6..0)."""
        loss_orig = self.update_online(obs, action, reward, next_obs, next_mask, done)

        flipped_obs = np.ascontiguousarray(obs[:, :, ::-1])
        flipped_next_obs = np.ascontiguousarray(next_obs[:, :, ::-1])
        flipped_next_mask = np.ascontiguousarray(next_mask[::-1])
        flipped_action = 6 - action

        loss_flip = self.update_online(
            flipped_obs, flipped_action, reward, flipped_next_obs, flipped_next_mask, done
        )
        return 0.5 * (loss_orig + loss_flip)

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def save(self, path: str):
        torch.save(self.q_net.state_dict(), path)

    def load(self, path: str):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))