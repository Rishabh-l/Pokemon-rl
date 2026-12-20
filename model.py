"""
Shared network definition.

Kept in one place so train_dqn.py and watch_agent.py can never drift apart.
Parameter names are unchanged from earlier versions, so old checkpoints
(checkpoints_v5/, checkpoints_v6/) still load.
"""

import torch.nn as nn


class DoubleDQN(nn.Module):
    """Dueling DQN head on top of the classic Nature-DQN conv stack."""

    def __init__(self, n_actions=7, in_channels=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(3136, 512), nn.ReLU(),
            nn.Linear(512, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(3136, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        # x: (batch, 84, 84, stack) uint8
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = self.conv(x)
        x = x.reshape(x.size(0), -1)
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
