# Scripts/tier1_4_Gen/genai_rep_denoise.py
from __future__ import annotations

from typing import Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def _encode_mu_logvar(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (mu, logvar) if available; otherwise returns (mu, zeros_like(mu)).
    Supports common CVAE APIs:
      - model.encode(x) -> (mu, logvar, ...)
      - model.encode(x) -> dict with 'mu','logvar'
      - model(x) -> dict with 'mu','logvar'
    """
    if hasattr(model, "encode") and callable(getattr(model, "encode")):
        out = model.encode(x)
        if isinstance(out, (tuple, list)):
            mu = out[0]
            logvar = out[1] if len(out) > 1 and out[1] is not None else torch.zeros_like(mu)
            return mu, logvar
        if isinstance(out, dict) and "mu" in out:
            mu = out["mu"]
            logvar = out.get("logvar", None)
            if logvar is None:
                logvar = torch.zeros_like(mu)
            return mu, logvar

    out = model(x)
    if isinstance(out, dict) and "mu" in out:
        mu = out["mu"]
        logvar = out.get("logvar", None)
        if logvar is None:
            logvar = torch.zeros_like(mu)
        return mu, logvar

    raise AttributeError("Cannot extract (mu, logvar). Ensure model.encode or forward returns dict with 'mu'.")


@torch.no_grad()
def _reconstruct(model: nn.Module, x: torch.Tensor, mu: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Tries to reconstruct x̂. Supports:
      - model.decode(z)
      - model(x) -> dict with 'x_recon'/'recon'/'xhat'
    Falls back to returning x (recon_err=0) if reconstruction is not available.
    """
    # Forward dict recon
    try:
        out = model(x)
        if isinstance(out, dict):
            for k in ["x_recon", "recon", "xhat", "x_hat"]:
                if k in out and out[k] is not None:
                    xr = out[k]
                    if isinstance(xr, torch.Tensor) and xr.shape == x.shape:
                        return xr
    except Exception:
        pass

    # decode(mu) if possible
    if mu is not None and hasattr(model, "decode") and callable(getattr(model, "decode")):
        try:
            xr = model.decode(mu)
            if isinstance(xr, dict):
                for k in ["x_recon", "recon", "xhat", "x_hat", "x"]:
                    if k in xr and xr[k] is not None:
                        xr = xr[k]
                        break
            if isinstance(xr, torch.Tensor) and xr.shape == x.shape:
                return xr
        except Exception:
            pass

    # safe fallback
    return x


@torch.no_grad()
def extract_rep_denoise_features(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch: int = 4096,
) -> Dict[str, np.ndarray]:
    """
    Returns a dict of arrays:
      mu        : (N, zdim)
      sigma     : (N, zdim)  where sigma = exp(0.5*logvar)
      kl        : (N,)       KL(q(z|x) || N(0,1))
      recon_mse : (N,)       per-sample MSE(x, xhat)
      recon_mae : (N,)       per-sample MAE(x, xhat)
    """
    model.eval()
    X = np.asarray(X, dtype=np.float32)

    mu_all, sigma_all, kl_all, mse_all, mae_all = [], [], [], [], []

    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
        mu, logvar = _encode_mu_logvar(model, xb)
        sigma = torch.exp(0.5 * logvar)

        # KL per sample: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)

        xhat = _reconstruct(model, xb, mu=mu)
        mse = torch.mean((xb - xhat).pow(2), dim=1)
        mae = torch.mean(torch.abs(xb - xhat), dim=1)

        mu_all.append(mu.detach().cpu().numpy())
        sigma_all.append(sigma.detach().cpu().numpy())
        kl_all.append(kl.detach().cpu().numpy())
        mse_all.append(mse.detach().cpu().numpy())
        mae_all.append(mae.detach().cpu().numpy())

    return {
        "mu": np.concatenate(mu_all, axis=0).astype(np.float32),
        "sigma": np.concatenate(sigma_all, axis=0).astype(np.float32),
        "kl": np.concatenate(kl_all, axis=0).astype(np.float32),
        "recon_mse": np.concatenate(mse_all, axis=0).astype(np.float32),
        "recon_mae": np.concatenate(mae_all, axis=0).astype(np.float32),
    }


@torch.no_grad()
def extract_mc_denoise_summaries(
    model: nn.Module,
    X: np.ndarray,
    n_samples: int = 20,
    device: torch.device = torch.device("cuda"),
    batch: int = 2048,
) -> Dict[str, np.ndarray]:
    """
    Monte-Carlo posterior sampling summaries for denoising/stability.

    We sample: z_s = mu + eps*sigma for s=1..S
    Then compute robust scalar summaries:
      z_std_mean : (N,) mean across latent dims of MC std
      z_iqr_mean : (N,) mean across latent dims of MC IQR (q75-q25)

    These two scalars capture how "unstable/noisy" the latent posterior is for each sample,
    which can help reduce ranking noise when appended to tabular features.
    """
    model.eval()
    X = np.asarray(X, dtype=np.float32)

    std_mean_all, iqr_mean_all = [], []

    S = int(max(1, n_samples))

    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
        mu, logvar = _encode_mu_logvar(model, xb)
        sigma = torch.exp(0.5 * logvar)

        zs = []
        for _ in range(S):
            eps = torch.randn_like(sigma)
            zs.append(mu + eps * sigma)
        Z = torch.stack(zs, dim=0)  # [S,B,D]

        z_std = Z.std(dim=0)  # [B,D]
        z_q25 = torch.quantile(Z, 0.25, dim=0)
        z_q75 = torch.quantile(Z, 0.75, dim=0)
        z_iqr = (z_q75 - z_q25)  # [B,D]

        std_mean = z_std.mean(dim=1)  # [B]
        iqr_mean = z_iqr.mean(dim=1)  # [B]

        std_mean_all.append(std_mean.detach().cpu().numpy())
        iqr_mean_all.append(iqr_mean.detach().cpu().numpy())

    return {
        "z_std_mean": np.concatenate(std_mean_all, axis=0).astype(np.float32),
        "z_iqr_mean": np.concatenate(iqr_mean_all, axis=0).astype(np.float32),
    }


def build_X_genai_denoised(
    X: np.ndarray,
    rep: Dict[str, np.ndarray],
    mc: Optional[Dict[str, np.ndarray]] = None,
    use_mu: bool = True,
    use_sigma: bool = True,
    use_kl: bool = True,
    use_recon: bool = True,
    use_mc: bool = True,
) -> np.ndarray:
    """
    Convenience: concatenate X with selected rep-denoise features.

    If mc is provided and use_mc=True, also appends:
      z_std_mean, z_iqr_mean (each as 1D scalar column)
    """
    feats = [np.asarray(X, dtype=np.float32)]
    if use_mu:
        feats.append(rep["mu"])
    if use_sigma:
        feats.append(rep["sigma"])
    if use_kl:
        feats.append(rep["kl"][:, None])
    if use_recon:
        feats.append(rep["recon_mse"][:, None])
        feats.append(rep["recon_mae"][:, None])
    if use_mc and mc is not None:
        feats.append(mc["z_std_mean"][:, None])
        feats.append(mc["z_iqr_mean"][:, None])
    return np.concatenate(feats, axis=1).astype(np.float32)
