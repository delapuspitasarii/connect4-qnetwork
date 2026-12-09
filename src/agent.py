import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.buffer import ReplayBuffer
from src.model import ConnectFourCNNQNet, ConnectFourMLPQNet


class DQNAgent:
    def __init__(
        self,
        arch: str = "cnn",
        lr: float = 1e-3,
        gamma: float = 0.95,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.9985,
        buffer_capacity: int = 20000,
        batch_size: int = 64,
        min_buffer_size: int = 500,
        target_update_freq: int = 100,
        grad_clip: float = 1.0,
        device: torch.device | None = None,
    ):
        self.arch = arch
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        net_cls = ConnectFourCNNQNet if arch == "cnn" else ConnectFourMLPQNet
        self.q_net = net_cls().to(self.device)
        self.target_net = net_cls().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.learn_steps = 0

    @torch.no_grad()
    def select_action(self, state: np.ndarray, action_mask: np.ndarray, eval_mode: bool = False) -> int:
        legal_cols = np.flatnonzero(action_mask == 1)
        if not eval_mode and random.random() < self.epsilon:
            return int(np.random.choice(legal_cols))

        state_t = torch.from_numpy(state).unsqueeze(0).to(self.device)
        q_values = self.q_net(state_t).squeeze(0).cpu().numpy()

        # Action Masking: kolom penuh diberi nilai -inf
        masked_q = np.where(action_mask == 1, q_values, -1e9)
        best_val = np.max(masked_q)
        best_actions = np.flatnonzero(np.isclose(masked_q, best_val))
        return int(np.random.choice(best_actions))

    def train_step(self) -> float:
        if len(self.replay_buffer) < self.min_buffer_size:
            return 0.0

        states, actions, rewards, next_states, next_masks, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        next_masks_t = torch.from_numpy(next_masks).to(self.device)
        dones_t = torch.from_numpy(dones).to(self.device)

        current_q = self.q_net(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            next_q_all = self.target_net(next_states_t)
            next_q_masked = next_q_all.masked_fill(next_masks_t == 0, -1e9)
            max_next_q = next_q_masked.max(dim=1).values
            max_next_q = torch.where(next_masks_t.sum(dim=1) > 0, max_next_q, torch.zeros_like(max_next_q))
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * max_next_q

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)