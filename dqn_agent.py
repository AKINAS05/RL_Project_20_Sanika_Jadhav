"""
Deep Q-Network (DQN) Agent for Adaptive Traffic Signal Control

Architecture:
- Double DQN to reduce overestimation bias
- Prioritized Experience Replay for efficient learning
- Dueling network architecture (Value + Advantage streams)
- Target network for stable training
"""

import numpy as np
import random
from collections import deque, namedtuple
import os

# Try importing torch; fall back to numpy-based DQN if unavailable
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ── Experience tuple ──────────────────────────────────────────────────────────
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


# ═══════════════════════════════════════════════════════════════════════════════
# NEURAL NETWORK COMPONENTS (PyTorch)
# ═══════════════════════════════════════════════════════════════════════════════

if TORCH_AVAILABLE:

    class DuelingDQN(nn.Module):
        """
        Dueling DQN Architecture:
        Separates state value V(s) and action advantages A(s,a)
        Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        This allows the network to learn state values without an action,
        critical for traffic states where not all actions matter equally.
        """

        def __init__(self, state_size: int, action_size: int, hidden_sizes=(128, 128)):
            super().__init__()

            # Shared feature extractor
            layers = []
            in_size = state_size
            for h in hidden_sizes:
                layers += [nn.Linear(in_size, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.1)]
                in_size = h
            self.feature_net = nn.Sequential(*layers)

            # Value stream  V(s)
            self.value_stream = nn.Sequential(
                nn.Linear(in_size, 64), nn.ReLU(),
                nn.Linear(64, 1)
            )

            # Advantage stream  A(s, a)
            self.advantage_stream = nn.Sequential(
                nn.Linear(in_size, 64), nn.ReLU(),
                nn.Linear(64, action_size)
            )

            # Xavier initialization
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

        def forward(self, x):
            features = self.feature_net(x)
            value = self.value_stream(features)
            advantage = self.advantage_stream(features)
            # Combine: subtract mean advantage for identifiability
            q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
            return q_values


# ═══════════════════════════════════════════════════════════════════════════════
# PRIORITIZED EXPERIENCE REPLAY
# ═══════════════════════════════════════════════════════════════════════════════

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER):
    Samples transitions with higher TD-error more frequently,
    enabling faster learning from rare but important experiences.
    """

    def __init__(self, capacity: int = 50000, alpha: float = 0.6, beta: float = 0.4):
        self.capacity = capacity
        self.alpha = alpha      # priority exponent
        self.beta = beta        # IS correction exponent
        self.beta_increment = 0.001
        self.epsilon = 1e-6     # avoid zero priority

        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, experience: Experience):
        max_priority = self.priorities[:self.size].max() if self.size > 0 else 1.0
        if self.size < self.capacity:
            self.buffer.append(experience)
            self.size += 1
        else:
            self.buffer[self.pos] = experience
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int):
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)
        experiences = [self.buffer[i] for i in indices]

        # Importance sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        return experiences, indices, weights

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + self.epsilon

    def __len__(self):
        return self.size


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DQN AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class DQNAgent:
    """
    Double Dueling DQN Agent with Prioritized Experience Replay.

    Hyperparameters tuned for traffic signal control:
    - Low learning rate for stable convergence
    - High discount (gamma) since rewards are long-horizon
    - Soft target update (tau) for stability
    """

    def __init__(
        self,
        state_size: int = 14,
        action_size: int = 2,
        learning_rate: float = 0.0005,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        tau: float = 0.005,           # soft update coefficient
        batch_size: int = 64,
        update_every: int = 4,
        hidden_sizes: tuple = (256, 256),
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.tau = tau
        self.batch_size = batch_size
        self.update_every = update_every
        self.step_count = 0

        self.memory = PrioritizedReplayBuffer(capacity=100_000)

        if TORCH_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy_net = DuelingDQN(state_size, action_size, hidden_sizes).to(self.device)
            self.target_net = DuelingDQN(state_size, action_size, hidden_sizes).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5000, gamma=0.9)
        else:
            # Numpy fallback: simple Q-table with linear approximation
            self.device = None
            self.q_weights = np.random.randn(state_size, action_size) * 0.01

        # Logging
        self.losses = []
        self.rewards_log = []
        self.epsilon_log = []

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        if TORCH_AVAILABLE:
            with torch.no_grad():
                s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(s)
                return q_values.argmax().item()
        else:
            return int(np.argmax(state @ self.q_weights))

    def store(self, state, action, reward, next_state, done):
        self.memory.push(Experience(state, action, reward, next_state, done))

    def learn(self) -> float:
        """Sample from replay buffer and update network weights"""
        if len(self.memory) < self.batch_size:
            return 0.0

        self.step_count += 1
        if self.step_count % self.update_every != 0:
            return 0.0

        experiences, indices, weights = self.memory.sample(self.batch_size)

        if TORCH_AVAILABLE:
            loss, td_errors = self._torch_update(experiences, weights)
        else:
            loss, td_errors = self._numpy_update(experiences)

        # Update priorities
        self.memory.update_priorities(indices, td_errors)

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.losses.append(loss)

        return loss

    def _torch_update(self, experiences, weights):
        """PyTorch Double DQN update"""
        states      = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions     = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards     = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones       = torch.FloatTensor([e.done for e in experiences]).to(self.device)
        ws          = torch.FloatTensor(weights).to(self.device)

        # --- Current Q values ---
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # --- Double DQN target ---
        with torch.no_grad():
            # Action selected by policy net
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            # Value from target net
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # --- Weighted Huber loss ---
        td_errors = (target_q - current_q).detach().cpu().numpy()
        loss = (ws * F.smooth_l1_loss(current_q, target_q, reduction='none')).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10)
        self.optimizer.step()
        self.scheduler.step()

        # --- Soft target update ---
        for p, tp in zip(self.policy_net.parameters(), self.target_net.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        return loss.item(), td_errors

    def _numpy_update(self, experiences):
        """Fallback linear approximation update"""
        td_errors = []
        total_loss = 0.0
        for e in experiences:
            q = e.state @ self.q_weights
            q_next = e.next_state @ self.q_weights
            target = e.reward + self.gamma * np.max(q_next) * (1 - e.done)
            td_err = target - q[e.action]
            td_errors.append(td_err)
            self.q_weights[:, e.action] += 0.001 * td_err * e.state
            total_loss += td_err ** 2
        return total_loss / len(experiences), np.array(td_errors)

    def save(self, path: str):
        """Save model weights"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if TORCH_AVAILABLE:
            torch.save({
                'policy_net': self.policy_net.state_dict(),
                'target_net': self.target_net.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'epsilon': self.epsilon,
                'step_count': self.step_count,
            }, path)
        else:
            np.save(path.replace('.pth', '.npy'), self.q_weights)

    def load(self, path: str):
        """Load model weights"""
        if TORCH_AVAILABLE and os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_net'])
            self.target_net.load_state_dict(checkpoint['target_net'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.epsilon = checkpoint['epsilon']
            self.step_count = checkpoint['step_count']
