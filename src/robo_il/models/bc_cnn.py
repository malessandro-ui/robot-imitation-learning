from __future__ import annotations

import torch
import torch.nn as nn


class BCCNNPolicy(nn.Module):
    """
    BC policy that works in two modes:
      - vision-only: forward(x_img) -> action
      - vision+proprio: forward(x_img, x_prop) -> action

    x_img: (B, C, H, W) float32 in [0,1]
    x_prop: (B, P) float32 (optional)
    output: (B, 4) float32 (action)
    """

    def __init__(self, in_ch: int, proprio_dim: int = 0, act_dim: int = 4):
        super().__init__()
        self.proprio_dim = int(proprio_dim)

        # Simple CNN encoder
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # MLP head
        feat_dim = 256 + self.proprio_dim
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, act_dim),
        )

    def forward(self, x_img: torch.Tensor, x_prop: torch.Tensor | None = None) -> torch.Tensor:
        z = self.cnn(x_img).flatten(1)  # (B,256)

        if self.proprio_dim > 0:
            if x_prop is None:
                # if model expects proprio but caller didn't provide, use zeros
                x_prop = torch.zeros((z.shape[0], self.proprio_dim), device=z.device, dtype=z.dtype)
            z = torch.cat([z, x_prop], dim=1)

        return self.mlp(z)
