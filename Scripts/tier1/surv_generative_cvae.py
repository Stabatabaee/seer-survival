# Scripts/tier1/surv_generative_cvae.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from Scripts.config import PROJECT_ROOT, DEVICE
try:
    from Scripts.data_preprocessing import load_and_prepare_data
except Exception:
    load_and_prepare_data = None

from Scripts.tier1.surv_generative_cvae_utils import (
    safe_softplus,
    weibull_nll_right_censor,
    sanity_check_weibull_nll,
)


@dataclass
class CVAESurvConfig:
    latent_dim: int = 32
    hidden_dim: int = 128
    dropout: float = 0.10

    lr: float = 1e-3
    weight_decay: float = 1e-5

    epochs: int = 80
    batch_size: int = 256

    beta_kl: float = 0.10
    gamma_surv: float = 1.0
    recon_weight: float = 1.0

    val_frac: float = 0.15
    seed: int = 42

    out_dir: str = "Output"
    ckpt_name: str = "cvae_surv_weibull_pretrain.pth"


class SurvTensorDataset(Dataset):
    def __init__(self, x: np.ndarray, t: np.ndarray, e: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.t = torch.tensor(t, dtype=torch.float32).view(-1, 1)
        self.e = torch.tensor(e, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.t[idx], self.e[idx]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class CVAESurvWeibull(nn.Module):
    """
    CVAE with Weibull survival head p(t | x, z)
    """

    def __init__(self, x_dim: int, cfg: CVAESurvConfig):
        super().__init__()
        self.x_dim = x_dim
        self.cfg = cfg

        self.encoder = MLP(x_dim, 2 * cfg.latent_dim, cfg.hidden_dim, cfg.dropout)
        self.decoder = MLP(cfg.latent_dim + x_dim, x_dim, cfg.hidden_dim, cfg.dropout)
        self.surv_head = MLP(cfg.latent_dim + x_dim, 2, cfg.hidden_dim, cfg.dropout)

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        return mu, logvar

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)

        x_hat = self.decoder(torch.cat([z, x], dim=1))

        surv_out = self.surv_head(torch.cat([z, x], dim=1))
        k = safe_softplus(surv_out[:, 0:1])
        lam = safe_softplus(surv_out[:, 1:2])

        return {"x_hat": x_hat, "mu": mu, "logvar": logvar, "z": z, "k": k, "lam": lam}


def mse_recon(x_hat, x):
    return F.mse_loss(x_hat, x, reduction="none").sum(dim=1)


def kl_diag_gaussian(mu, logvar):
    return 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1)


def train_cvae_surv(cfg: CVAESurvConfig) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device(DEVICE)
    print("[A2 sanity]", sanity_check_weibull_nll(device=str(device)))

    X_train, _, t_train, _, e_train, _ = load_and_prepare_data(PROJECT_ROOT)
    x_dim = int(X_train.shape[1])

    n = len(X_train)
    idx = np.random.permutation(n)
    n_val = int(cfg.val_frac * n)
    va_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    dl_tr = DataLoader(
        SurvTensorDataset(X_train[tr_idx], t_train[tr_idx], e_train[tr_idx]),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    dl_va = DataLoader(
        SurvTensorDataset(X_train[va_idx], t_train[va_idx], e_train[va_idx]),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    model = CVAESurvWeibull(x_dim=x_dim, cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    out_dir = Path(PROJECT_ROOT) / cfg.out_dir
    out_dir.mkdir(exist_ok=True, parents=True)
    ckpt_path = out_dir / cfg.ckpt_name

    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for x, t, e in dl_tr:
            x, t, e = x.to(device), t.to(device), e.to(device)
            out = model(x)

            loss = (
                cfg.recon_weight * mse_recon(out["x_hat"], x).mean()
                + cfg.beta_kl * kl_diag_gaussian(out["mu"], out["logvar"]).mean()
                + cfg.gamma_surv * weibull_nll_right_censor(t, e, out["k"], out["lam"]).mean()
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vals = []
            for x, t, e in dl_va:
                x, t, e = x.to(device), t.to(device), e.to(device)
                out = model(x)
                v = (
                    cfg.recon_weight * mse_recon(out["x_hat"], x).mean()
                    + cfg.beta_kl * kl_diag_gaussian(out["mu"], out["logvar"]).mean()
                    + cfg.gamma_surv * weibull_nll_right_censor(t, e, out["k"], out["lam"]).mean()
                )
                vals.append(float(v.item()))
            val_loss = float(np.mean(vals))

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "x_dim": int(x_dim),
                    "cfg": cfg.__dict__,
                    "state_dict": best_state,
                    "best_val_loss": float(best_val),
                },
                ckpt_path,
            )

        print(f"[A1] Epoch {epoch:03d}/{cfg.epochs} | ValLoss: {val_loss:.4f} | Best: {best_val:.4f}")

    print(f"[A1] Saved best checkpoint to: {ckpt_path}")
    return ckpt_path


def main():
    cfg = CVAESurvConfig()
    train_cvae_surv(cfg)


if __name__ == "__main__":
    main()
