from __future__ import annotations

import math
import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Sinusoidal timestep embeddings. t: (B,) long
    returns: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class ImageEncoder(nn.Module):
    def __init__(self, in_ch: int, out_dim: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, 84, 84)
            n_flat = self.cnn(dummy).view(1, -1).shape[1]

        self.head = nn.Sequential(
            nn.Linear(n_flat, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, rgb):
        x = self.cnn(rgb).flatten(1)
        return self.head(x)


class DiffusionDenoiser(nn.Module):
    """
    Predict epsilon (noise) for action sequence x_t, conditioned on obs + timestep.
    x_t: (B, H, A)
    cond: (B, C)
    t: (B,)
    output: (B, H, A)
    """
    def __init__(self, cond_dim: int, horizon: int, action_dim: int, t_embed_dim: int = 128, hidden: int = 512):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.t_embed_dim = t_embed_dim

        in_dim = horizon * action_dim + cond_dim + t_embed_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, horizon * action_dim),
        )

    def forward(self, x_t, cond, t):
        B, H, A = x_t.shape
        assert H == self.horizon and A == self.action_dim

        t_emb = timestep_embedding(t, self.t_embed_dim)  # (B, tdim)
        x_flat = x_t.reshape(B, H * A)
        inp = torch.cat([x_flat, cond, t_emb], dim=1)
        eps = self.net(inp).reshape(B, H, A)
        return eps


class DiffusionPolicyLite(nn.Module):
    """
    End-to-end:
      cond = [img_feat, proprio]
      denoise action sequence with DDPM-style epsilon prediction
    """
    def __init__(self, frame_stack: int, horizon: int = 16, action_dim: int = 4, img_dim: int = 256, proprio_dim: int = 7):
        super().__init__()
        self.frame_stack = frame_stack
        self.horizon = horizon
        self.action_dim = action_dim

        self.img = ImageEncoder(in_ch=3 * frame_stack, out_dim=img_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(img_dim + proprio_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.denoiser = DiffusionDenoiser(cond_dim=256, horizon=horizon, action_dim=action_dim)

    def encode_cond(self, rgb, proprio):
        img_feat = self.img(rgb)
        cond = torch.cat([img_feat, proprio], dim=1)
        return self.cond_proj(cond)

    def forward(self, x_t, rgb, proprio, t):
        cond = self.encode_cond(rgb, proprio)
        return self.denoiser(x_t, cond, t)
