from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class DiffusionSchedule:
    timesteps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 0.02
    schedule: str = "cosine"  # "linear" | "cosine"


def _cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine schedule from Nichol & Dhariwal.
    Returns betas shape (T,)
    """
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-8, 0.999)


def make_schedule(cfg: DiffusionSchedule, device: torch.device) -> Tuple[torch.Tensor, ...]:
    T = cfg.timesteps
    if cfg.schedule == "linear":
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, T, device=device)
    elif cfg.schedule == "cosine":
        betas = _cosine_beta_schedule(T).to(device)
    else:
        raise ValueError(f"Unknown schedule: {cfg.schedule}")

    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    return betas, alphas, alpha_bar, sqrt_alpha_bar, sqrt_one_minus_alpha_bar


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Extract coefficients at batch timesteps t.
    a: (T,)
    t: (B,) long
    returns: (B, 1, 1) ... broadcastable to x_shape
    """
    out = a.gather(0, t)
    while out.dim() < len(x_shape):
        out = out.unsqueeze(-1)
    return out


def q_sample(x0: torch.Tensor, t: torch.Tensor, sqrt_alpha_bar: torch.Tensor, sqrt_one_minus_alpha_bar: torch.Tensor, noise: torch.Tensor):
    """
    Forward diffusion: x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*noise
    x0: (B, H, A)
    """
    sa = extract(sqrt_alpha_bar, t, x0.shape)
    so = extract(sqrt_one_minus_alpha_bar, t, x0.shape)
    return sa * x0 + so * noise


@torch.no_grad()
def p_sample_ddpm(model, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor,
                  betas: torch.Tensor, alphas: torch.Tensor, alpha_bar: torch.Tensor):
    """
    One reverse step for DDPM predicting epsilon (noise).
    x_t: (B, H, A)
    cond: (B, C)
    t: (B,) long
    """
    eps_pred = model(x_t, cond, t)  # (B,H,A)

    beta_t = extract(betas, t, x_t.shape)
    alpha_t = extract(alphas, t, x_t.shape)
    alpha_bar_t = extract(alpha_bar, t, x_t.shape)

    # mean of p(x_{t-1} | x_t)
    mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred)

    # if t == 0 => return mean (no noise)
    noise = torch.randn_like(x_t)
    nonzero_mask = (t != 0).float()
    while nonzero_mask.dim() < mean.dim():
        nonzero_mask = nonzero_mask.unsqueeze(-1)

    sigma = torch.sqrt(beta_t)
    return mean + nonzero_mask * sigma * noise


@torch.no_grad()
def sample_action_sequence(model, cond: torch.Tensor, horizon: int, action_dim: int,
                           schedule: DiffusionSchedule, device: torch.device):
    """
    Sample x0 ~ p(x0 | cond) via iterative DDPM.
    Returns: (B, horizon, action_dim)
    """
    B = cond.shape[0]
    betas, alphas, alpha_bar, _, _ = make_schedule(schedule, device=device)

    x_t = torch.randn(B, horizon, action_dim, device=device)
    T = schedule.timesteps

    for i in reversed(range(T)):
        t = torch.full((B,), i, device=device, dtype=torch.long)
        x_t = p_sample_ddpm(model, x_t, cond, t, betas, alphas, alpha_bar)

    return x_t
