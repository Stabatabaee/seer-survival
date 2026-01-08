# Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai.py
# Tier-1.4 (GenAI) + Tier-1++:
#   CVAE + (Cox(X), Cox(X+mu), Cox(X+GenAI), DT-feats) OOF stacking
#   + single Rank-Linear meta-learner (C-index surrogate), NO leakage.
#
# GenAI upgrade (this version):
#   - Uses rep-denoise features (mu, sigma summaries, KL, recon)
#   - PLUS MC posterior sampling stability summaries: z_std_mean, z_iqr_mean
#
# This is the "real denoising" move: use posterior uncertainty to reduce ranking variance.

from __future__ import annotations

import os
import json
import random
import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib.util
import sys

from Scripts.tier1_4_Gen.genai_rep_denoise import (
    extract_rep_denoise_features,
    extract_mc_denoise_summaries,
)


# ----------------------------
# Repro / device
# ----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str) -> torch.device:
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ----------------------------
# Robust data loader import
# ----------------------------
def resolve_load_and_prepare_data(loader_path: Optional[str]):
    """
    Returns load_and_prepare_data(project_root: Path) -> (Xtr, Xte, ttr, tte, etr, ete)
    """
    if loader_path is not None and str(loader_path).strip():
        lp = Path(loader_path).expanduser().resolve()
        if not lp.exists():
            raise FileNotFoundError(f"--loader_path not found: {lp}")

        spec = importlib.util.spec_from_file_location("external_data_preprocessing", str(lp))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import module from --loader_path: {lp}")

        mod = importlib.util.module_from_spec(spec)
        sys.modules["external_data_preprocessing"] = mod
        spec.loader.exec_module(mod)  # type: ignore

        if not hasattr(mod, "load_and_prepare_data"):
            raise AttributeError(f"{lp} does not define load_and_prepare_data(...)")
        return getattr(mod, "load_and_prepare_data")

    try:
        from Scripts.data_preprocessing import load_and_prepare_data  # type: ignore
        return load_and_prepare_data
    except Exception as e:
        raise ModuleNotFoundError(
            "Could not import Scripts.data_preprocessing. Provide --loader_path /path/to/data_preprocessing.py"
        ) from e


# ----------------------------
# C-index (Harrell)
# ----------------------------
def concordance_index(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> float:
    t = times.reshape(-1)
    e = events.reshape(-1).astype(bool)
    r = risks.reshape(-1)

    concordant = 0.0
    tied = 0.0
    comparable = 0.0

    for i in range(len(t)):
        if not e[i]:
            continue
        ti = t[i]
        ri = r[i]
        for j in range(len(t)):
            if ti < t[j]:
                comparable += 1.0
                if ri > r[j]:
                    concordant += 1.0
                elif ri == r[j]:
                    tied += 1.0

    if comparable == 0:
        return 0.5
    return (concordant + 0.5 * tied) / comparable


# ----------------------------
# Stratify by event + time bins
# ----------------------------
def stratify_event_time_bins(t: np.ndarray, e: np.ndarray, n_bins: int, min_per_stratum: int) -> np.ndarray:
    t = np.asarray(t).astype(float)
    e = np.asarray(e).astype(int)

    if n_bins <= 1:
        return e.copy()

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(t, qs))
    if len(edges) <= 2:
        tb = np.zeros_like(t, dtype=int)
        return e * 1 + tb

    tb = np.searchsorted(edges[1:-1], t, side="right")
    B = int(tb.max()) + 1
    stratum = e * B + tb

    while True:
        ok = True
        for s in np.unique(stratum):
            if np.sum(stratum == s) < min_per_stratum:
                ok = False
                break
        if ok or B <= 1:
            return stratum
        B_new = max(1, B // 2)
        tb = np.floor(tb * (B_new / B)).astype(int)
        tb = np.clip(tb, 0, B_new - 1)
        B = B_new
        stratum = e * B + tb


def stratified_split_indices(strata: np.ndarray, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    strata = np.asarray(strata).astype(int)
    tr_idx_list, va_idx_list = [], []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        va_idx_list.append(idx[:n_val])
        tr_idx_list.append(idx[n_val:])
    tr = np.concatenate(tr_idx_list) if tr_idx_list else np.array([], dtype=int)
    va = np.concatenate(va_idx_list) if va_idx_list else np.array([], dtype=int)
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def make_kfold_indices(strata: np.ndarray, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    strata = np.asarray(strata).astype(int)

    per_fold = [[] for _ in range(k)]
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        for i, idv in enumerate(idx):
            per_fold[i % k].append(int(idv))

    folds = []
    all_idx = np.arange(len(strata))
    for f in range(k):
        va = np.array(per_fold[f], dtype=int)
        tr = np.setdiff1d(all_idx, va, assume_unique=False)
        folds.append((tr, va))
    return folds


# ----------------------------
# KM censoring G(t) for IPCW
# ----------------------------
class KaplanMeierCensoring:
    def __init__(self):
        self.unique_times: Optional[np.ndarray] = None
        self.G: Optional[np.ndarray] = None
        self.eps = 1e-6

    def fit(self, t: np.ndarray, e: np.ndarray) -> None:
        t = np.asarray(t, dtype=np.float64)
        e = np.asarray(e, dtype=np.int32)
        c = 1 - e

        order = np.argsort(t)
        t_sorted = t[order]
        c_sorted = c[order]

        uniq = np.unique(t_sorted)
        n = len(t_sorted)
        at_risk = n
        surv = 1.0

        times, Gvals = [], []
        for ut in uniq:
            mask = (t_sorted == ut)
            d_c = int(np.sum(c_sorted[mask] == 1))
            if at_risk > 0:
                surv *= (1.0 - d_c / max(at_risk, 1))
            times.append(float(ut))
            Gvals.append(float(surv))
            at_risk -= int(np.sum(mask))

        self.unique_times = np.asarray(times, dtype=np.float64)
        self.G = np.asarray(Gvals, dtype=np.float64)

    def predict_G(self, t_query: np.ndarray) -> np.ndarray:
        if self.unique_times is None or self.G is None:
            raise RuntimeError("KM censoring not fitted.")
        tq = np.asarray(t_query, dtype=np.float64)
        idx = np.searchsorted(self.unique_times, tq, side="right") - 1
        idx = np.clip(idx, -1, len(self.G) - 1)
        out = np.ones_like(tq, dtype=np.float64)
        valid = idx >= 0
        out[valid] = self.G[idx[valid]]
        return np.clip(out, self.eps, 1.0)


# ----------------------------
# CVAE loader (robust)
# ----------------------------
def _import_module(module_path: str):
    import importlib
    return importlib.import_module(module_path)


def _filter_kwargs_for_callable(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    import inspect
    sig = inspect.signature(callable_obj)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def _instantiate_cfg(model_module, cfg_dict: Optional[Dict[str, Any]]) -> Any:
    cfg_dict = cfg_dict or {}
    for name in ["CVAESurvConfig", "CVAESurvWeibullConfig", "Config", "ModelConfig"]:
        if hasattr(model_module, name):
            cfg_cls = getattr(model_module, name)
            try:
                filtered = _filter_kwargs_for_callable(cfg_cls, cfg_dict)
                return cfg_cls(**filtered)
            except Exception:
                try:
                    return cfg_cls()
                except Exception:
                    pass
    return cfg_dict


def _try_instantiate_model(model_cls, x_dim: int, cfg_obj: Any, device: torch.device):
    attempts = [
        lambda: model_cls(**_filter_kwargs_for_callable(model_cls, {"x_dim": x_dim, "cfg": cfg_obj})),
        lambda: model_cls(**_filter_kwargs_for_callable(model_cls, {"cfg": cfg_obj, "x_dim": x_dim})),
        lambda: model_cls(x_dim, cfg_obj),
        lambda: model_cls(cfg_obj, x_dim),
    ]
    last_err = None
    for fn in attempts:
        try:
            m = fn()
            return m.to(device)
        except Exception as e:
            last_err = e
    raise TypeError(f"Could not instantiate model {model_cls.__name__}: {last_err}")


def load_cvae_from_ckpt(
    ckpt_path: str,
    device: torch.device,
    model_module: Optional[str] = None,
    model_class: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu")

    x_dim = None
    for k in ["x_dim", "input_dim", "in_dim"]:
        if k in ckpt:
            x_dim = int(ckpt[k])
            break
    if x_dim is None and "meta" in ckpt and isinstance(ckpt["meta"], dict) and "x_dim" in ckpt["meta"]:
        x_dim = int(ckpt["meta"]["x_dim"])
    if x_dim is None:
        raise KeyError("Could not infer x_dim from checkpoint.")

    cfg_dict = None
    if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
        cfg_dict = ckpt["cfg"]
    elif "config" in ckpt and isinstance(ckpt["config"], dict):
        cfg_dict = ckpt["config"]
    elif "meta" in ckpt and isinstance(ckpt["meta"], dict):
        cfg_dict = ckpt["meta"].get("cfg", None)

    if model_module is None:
        mm = None
        if "meta" in ckpt and isinstance(ckpt["meta"], dict):
            mm = ckpt["meta"].get("model_module", None)
        model_module = mm or "Scripts.tier1.surv_generative_cvae"

    mod = _import_module(model_module)

    if model_class is None:
        mc = None
        if "meta" in ckpt and isinstance(ckpt["meta"], dict):
            mc = ckpt["meta"].get("model_class", None)
        model_class = mc

    candidate_model_names = [model_class] if model_class else []
    candidate_model_names += ["CVAESurvWeibull", "CVAESurv", "CVAE", "Model"]

    model_cls = None
    for name in candidate_model_names:
        if name and hasattr(mod, name):
            model_cls = getattr(mod, name)
            model_class = name
            break
    if model_cls is None:
        raise AttributeError(f"{model_module} does not expose any of: {candidate_model_names}")

    cfg_obj = _instantiate_cfg(mod, cfg_dict)
    model = _try_instantiate_model(model_cls, x_dim=x_dim, cfg_obj=cfg_obj, device=device)

    sd = ckpt.get("model_state_dict", None) or ckpt.get("state_dict", None) or ckpt.get("model", None)
    if sd is None:
        raise KeyError("No model weights found in ckpt (expected model_state_dict/state_dict).")
    model.load_state_dict(sd, strict=False)

    feature_cols = ckpt.get("feature_columns", None) if isinstance(ckpt.get("feature_columns", None), list) else None
    meta = {"x_dim": x_dim, "model_module": model_module, "model_class": model_class, "feature_columns": feature_cols}
    print(f"[Tier1.4] Loaded CVAE from {ckpt_path} | class={model_class} x_dim={x_dim}")
    return model, meta


@torch.no_grad()
def extract_mu(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "encode") and callable(getattr(model, "encode")):
        out = model.encode(x)
        if isinstance(out, (tuple, list)) and len(out) >= 1:
            return out[0]
        if isinstance(out, dict) and "mu" in out:
            return out["mu"]
    out = model(x)
    if isinstance(out, dict) and "mu" in out:
        return out["mu"]
    raise AttributeError("Cannot extract mu from CVAE. Ensure forward returns dict with 'mu' or model has encode().")


# ----------------------------
# Base models: Cox + DT
# ----------------------------
class CoxMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, depth: int = 3, dropout: float = 0.10):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


def cox_ph_loss(risk: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    risk = risk.reshape(-1)
    times = times.reshape(-1)
    events = events.reshape(-1)
    order = torch.argsort(times, descending=True)
    risk = risk[order]
    events = events[order]
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    return -(events * (risk - log_cumsum)).sum() / events.sum().clamp_min(1.0)


@torch.no_grad()
def predict_cox_risk(model: CoxMLP, X: np.ndarray, device: torch.device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(xb).detach().cpu().numpy())
    return np.concatenate(out, axis=0)


class DTHazardMLP(nn.Module):
    def __init__(self, in_dim: int, K: int, hidden: int = 256, depth: int = 3, dropout: float = 0.10):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, K)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_time_bins_quantile(times: np.ndarray, K: int) -> np.ndarray:
    t = np.asarray(times).astype(float)
    qs = np.linspace(0.0, 1.0, K + 1)
    edges = np.quantile(t, qs).astype(np.float64)
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6
    return edges


def dt_nll_loss(logits: torch.Tensor, t: torch.Tensor, e: torch.Tensor, edges) -> torch.Tensor:
    B, K = logits.shape
    h = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)

    edges_np = edges.detach().cpu().numpy() if isinstance(edges, torch.Tensor) else np.asarray(edges)
    t_np = t.detach().cpu().numpy().astype(float)
    k_np = np.searchsorted(edges_np[1:-1], t_np, side="right")
    k_np = np.clip(k_np, 0, K - 1)
    k = torch.as_tensor(k_np, dtype=torch.long, device=logits.device)

    idx = torch.arange(K, device=logits.device).view(1, K)
    k_col = k.view(B, 1)

    before = (idx < k_col)
    upto = (idx <= k_col)
    at = (idx == k_col)

    log1m = torch.log1p(-h)
    logh = torch.log(h)

    ll_cens = (log1m * upto).sum(dim=1)
    ll_event = (log1m * before).sum(dim=1) + (logh * at).sum(dim=1)
    ll = torch.where(e.view(-1) > 0.5, ll_event, ll_cens)
    return -ll.mean()


@torch.no_grad()
def dt_survival_from_logits(logits: np.ndarray) -> np.ndarray:
    h = 1.0 / (1.0 + np.exp(-logits))
    h = np.clip(h, 1e-6, 1.0 - 1e-6)
    return np.cumprod(1.0 - h, axis=1)


def dt_features_from_survival(S: np.ndarray, horizons_frac: List[float]) -> np.ndarray:
    N, K = S.shape
    feats = []
    for hf in horizons_frac:
        hf = float(max(1e-6, min(1.0, hf)))
        k = int(round(hf * (K - 1)))
        k = max(0, min(K - 1, k))
        Sk = np.clip(S[:, k], 1e-12, 1.0)
        feats.append(-np.log(Sk))
    Send = np.clip(S[:, -1], 1e-12, 1.0)
    feats.append(-np.log(Send))
    feats.append(1.0 - Send)
    return np.stack(feats, axis=1).astype(np.float32)


@torch.no_grad()
def dt_predict_logits(model: DTHazardMLP, X: np.ndarray, device: torch.device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(xb).detach().cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------
# Z-score
# ----------------------------
def zscore_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def zscore_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


# ----------------------------
# Rank-linear meta
# ----------------------------
class LinearRankMeta(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.w) + self.b


def build_comparable_pairs(t: np.ndarray, e: np.ndarray, max_pairs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    t = np.asarray(t).reshape(-1)
    e = np.asarray(e).reshape(-1).astype(int)

    events_idx = np.where(e == 1)[0]
    if len(events_idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    ii, jj = [], []
    attempts = 0
    while len(ii) < max_pairs and attempts < max_pairs * 10:
        attempts += 1
        i = int(events_idx[rng.randint(0, len(events_idx))])
        cand = np.where(t > t[i])[0]
        if len(cand) == 0:
            continue
        j = int(cand[rng.randint(0, len(cand))])
        ii.append(i)
        jj.append(j)
    return np.asarray(ii, dtype=int), np.asarray(jj, dtype=int)


def train_rank_linear(
    X_meta: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    device: torch.device,
    epochs: int,
    patience: int,
    lr: float,
    wd: float,
    max_pairs: int,
    seed: int,
    ipcw: bool,
    ipcw_cap: float,
    opt_name: str,
    lbfgs_max_iter: int,
    val_time_bins: int,
    val_min_per_stratum: int,
) -> Tuple[LinearRankMeta, float, int]:
    strata = stratify_event_time_bins(t, e, n_bins=val_time_bins, min_per_stratum=val_min_per_stratum)
    tr_idx, va_idx = stratified_split_indices(strata, val_frac=0.2, seed=seed)

    Xtr = X_meta[tr_idx]
    ttr = t[tr_idx]
    etr = e[tr_idx]
    Xva = X_meta[va_idx]
    tva = t[va_idx]
    eva = e[va_idx]

    km = None
    if ipcw:
        km = KaplanMeierCensoring()
        km.fit(ttr, etr)

    model = LinearRankMeta(X_meta.shape[1]).to(device)

    opt_name = opt_name.lower().strip()
    if opt_name == "lbfgs":
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=lr,
            max_iter=lbfgs_max_iter,
            line_search_fn="strong_wolfe",
        )
        outer_steps = max(1, min(epochs, 15))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
        outer_steps = epochs

    ii, jj = build_comparable_pairs(ttr, etr, max_pairs=max_pairs, seed=seed)
    if len(ii) == 0:
        with torch.no_grad():
            ci = concordance_index(tva, eva, np.zeros_like(tva))
        return model, float(ci), 0

    w_i = np.ones_like(ttr, dtype=np.float64)
    if ipcw and km is not None:
        G = km.predict_G(ttr)
        w_i = 1.0 / np.clip(G, 1e-6, 1.0)
        if ipcw_cap is not None and ipcw_cap > 0:
            w_i = np.clip(w_i, 0.0, float(ipcw_cap))

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    ii_t = torch.tensor(ii, dtype=torch.long, device=device)
    jj_t = torch.tensor(jj, dtype=torch.long, device=device)
    w_i_t = torch.tensor(w_i.astype(np.float32), device=device)

    def loss_fn() -> torch.Tensor:
        s = model(Xtr_t)
        logits = s[ii_t] - s[jj_t]
        loss_pair = F.softplus(-logits) * w_i_t[ii_t]
        loss = loss_pair.mean()
        if wd > 0:
            loss = loss + wd * (model.w.pow(2).sum())
        return loss

    best_ci, best_ep, bad = -1.0, 0, 0
    best_state = None

    for ep in range(1, outer_steps + 1):
        model.train()
        if opt_name == "lbfgs":

            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn()
                loss.backward()
                return loss

            optimizer.step(closure)
        else:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_scores = model(Xva_t).detach().cpu().numpy()
            ci = concordance_index(tva, eva, va_scores)

        if ci > best_ci + 1e-4:
            best_ci = float(ci)
            best_ep = ep
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best_ci), int(best_ep)


@torch.no_grad()
def predict_linear(model: LinearRankMeta, X: np.ndarray, device: torch.device, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(xb).detach().cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------
# Training base learners per fold
# ----------------------------
class CoxMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, depth: int = 3, dropout: float = 0.10):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


def train_cox_one_fold(
    Xtr: np.ndarray,
    ttr: np.ndarray,
    etr: np.ndarray,
    Xva: np.ndarray,
    tva: np.ndarray,
    eva: np.ndarray,
    device: torch.device,
    hidden: int,
    depth: int,
    dropout: float,
    lr: float,
    wd: float,
    epochs: int,
    patience: int,
    seed: int,
    batch_size: int,
) -> Tuple[CoxMLP, int, float]:
    set_seed(seed)
    model = CoxMLP(in_dim=Xtr.shape[1], hidden=hidden, depth=depth, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=max(5, patience // 4), min_lr=1e-6
    )

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ttr_t = torch.tensor(ttr, dtype=torch.float32, device=device)
    etr_t = torch.tensor(etr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)

    best_ci, best_ep, bad = -1.0, 0, 0
    best_state = None

    n = len(Xtr)
    bs = int(min(batch_size, max(64, n // 10)))

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = Xtr_t[idx]
            tb = ttr_t[idx]
            eb = etr_t[idx]
            loss = cox_ph_loss(model(xb), tb, eb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_risk = model(Xva_t).detach().cpu().numpy()
            ci = concordance_index(tva, eva, va_risk)

        sched.step(ci)
        if ci > best_ci + 1e-4:
            best_ci = float(ci)
            best_ep = ep
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, int(best_ep), float(best_ci)


def train_dt_one_fold(
    Xtr: np.ndarray,
    ttr: np.ndarray,
    etr: np.ndarray,
    Xva: np.ndarray,
    tva: np.ndarray,
    eva: np.ndarray,
    device: torch.device,
    K: int,
    edges: np.ndarray,
    hidden: int,
    depth: int,
    dropout: float,
    lr: float,
    wd: float,
    epochs: int,
    patience: int,
    seed: int,
    batch_size: int,
    dt_horizons: List[float],
) -> Tuple[DTHazardMLP, int, float]:
    set_seed(seed)
    model = DTHazardMLP(in_dim=Xtr.shape[1], K=K, hidden=hidden, depth=depth, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=max(5, patience // 4), min_lr=1e-6
    )

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ttr_t = torch.tensor(ttr, dtype=torch.float32, device=device)
    etr_t = torch.tensor(etr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)

    best_ci, best_ep, bad = -1.0, 0, 0
    best_state = None

    n = len(Xtr)
    bs = int(min(batch_size, max(64, n // 10)))

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = Xtr_t[idx]
            tb = ttr_t[idx]
            eb = etr_t[idx]
            loss = dt_nll_loss(model(xb), tb, eb, edges)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            logits_va = model(Xva_t).detach().cpu().numpy()
            S_va = dt_survival_from_logits(logits_va)
            dt_feats = dt_features_from_survival(S_va, dt_horizons)
            risk_va = dt_feats[:, len(dt_horizons)]
            ci = concordance_index(tva, eva, risk_va)

        sched.step(ci)
        if ci > best_ci + 1e-4:
            best_ci = float(ci)
            best_ep = ep
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, int(best_ep), float(best_ci)


def parse_float_list(s: str) -> List[float]:
    s = (s or "").strip()
    if not s:
        return []
    return [float(x) for x in s.split(",") if x.strip()]


def parse_wd_grid(s: str) -> List[float]:
    xs = parse_float_list(s)
    return xs if xs else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


# ----------------------------
# GenAI feature builder (quality scalars + MC stability scalars + mu)
# ----------------------------
def build_Xgen_quality(
    X: np.ndarray,
    rep: Dict[str, np.ndarray],
    mc: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Robust, low-variance GenAI features:

    Xgen = [
      X,
      mu,
      sigma_mean, sigma_std,
      KL,
      recon_mse, recon_mae,
      mc_z_std_mean, mc_z_iqr_mean
    ]
    """
    sig = rep["sigma"]
    sigma_mean = sig.mean(axis=1, keepdims=True)
    sigma_std = sig.std(axis=1, keepdims=True)

    return np.concatenate(
        [
            X.astype(np.float32),
            rep["mu"].astype(np.float32),
            sigma_mean.astype(np.float32),
            sigma_std.astype(np.float32),
            rep["kl"][:, None].astype(np.float32),
            rep["recon_mse"][:, None].astype(np.float32),
            rep["recon_mae"][:, None].astype(np.float32),
            mc["z_std_mean"][:, None].astype(np.float32),
            mc["z_iqr_mean"][:, None].astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--loader_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--model_module", type=str, default=None)
    ap.add_argument("--model_class", type=str, default=None)

    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--val_time_bins", type=int, default=5)
    ap.add_argument("--val_min_per_stratum", type=int, default=3)

    ap.add_argument("--k_bins", type=int, default=30)
    ap.add_argument("--dt_horizons", type=str, default="0.25,0.50,0.75")

    ap.add_argument("--hidden_base", type=int, default=256)
    ap.add_argument("--depth_base", type=int, default=3)
    ap.add_argument("--dropout_base", type=float, default=0.10)
    ap.add_argument("--batch_size", type=int, default=256)

    ap.add_argument("--epochs_base", type=int, default=200)
    ap.add_argument("--patience_base", type=int, default=30)
    ap.add_argument("--lr_base", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    # meta
    ap.add_argument("--epochs_meta", type=int, default=600)
    ap.add_argument("--patience_meta", type=int, default=80)
    ap.add_argument("--lr_meta", type=float, default=2e-3)
    ap.add_argument("--wd_grid", type=str, default="1e-5,1e-4,1e-3,1e-2,1e-1")
    ap.add_argument("--meta_opt", type=str, default="lbfgs", choices=["adam", "lbfgs"])
    ap.add_argument("--lbfgs_max_iter", type=int, default=200)

    ap.add_argument("--max_pairs", type=int, default=180000)
    ap.add_argument("--ipcw", type=int, default=1)
    ap.add_argument("--ipcw_cap", type=float, default=10.0)

    # MC denoise
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--mc_batch", type=int, default=2048)

    ap.add_argument("--save_tag", type=str, default="tier1Cpp_ranklinear_genai_mc20")

    args = ap.parse_args()

    os.chdir(args.project_root)
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"[Tier1.4-RL] device={device}")

    # ---- load data ----
    load_and_prepare_data = resolve_load_and_prepare_data(args.loader_path)
    Xtr, Xte, ttr, tte, etr, ete = load_and_prepare_data(Path(args.project_root))

    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    ttr = np.asarray(ttr, dtype=np.float32)
    tte = np.asarray(tte, dtype=np.float32)
    etr = np.asarray(etr, dtype=np.float32)
    ete = np.asarray(ete, dtype=np.float32)

    print(f"[Tier1.4-RL] Train={len(Xtr)} Test={len(Xte)} | events train/test={int(etr.sum())}/{int(ete.sum())}")

    # ---- load CVAE ----
    cvae, cvae_meta = load_cvae_from_ckpt(
        args.ckpt, device=device, model_module=args.model_module, model_class=args.model_class
    )
    cvae.eval()

    # ---- compute mu ----
    with torch.no_grad():
        mu_tr, mu_te = [], []
        bs_mu = 4096
        for i in range(0, len(Xtr), bs_mu):
            xb = torch.tensor(Xtr[i : i + bs_mu], dtype=torch.float32, device=device)
            mu_tr.append(extract_mu(cvae, xb).detach().cpu().numpy())
        for i in range(0, len(Xte), bs_mu):
            xb = torch.tensor(Xte[i : i + bs_mu], dtype=torch.float32, device=device)
            mu_te.append(extract_mu(cvae, xb).detach().cpu().numpy())
        mu_tr = np.concatenate(mu_tr, axis=0).astype(np.float32)
        mu_te = np.concatenate(mu_te, axis=0).astype(np.float32)

    Xmu_tr = np.concatenate([Xtr, mu_tr], axis=1).astype(np.float32)
    Xmu_te = np.concatenate([Xte, mu_te], axis=1).astype(np.float32)

    # ---- GenAI rep-denoise + MC summaries ----
    rep_tr = extract_rep_denoise_features(cvae, Xtr, device=device, batch=4096)
    rep_te = extract_rep_denoise_features(cvae, Xte, device=device, batch=4096)

    mc_tr = extract_mc_denoise_summaries(
        cvae, Xtr, n_samples=int(args.mc_samples), device=device, batch=int(args.mc_batch)
    )
    mc_te = extract_mc_denoise_summaries(
        cvae, Xte, n_samples=int(args.mc_samples), device=device, batch=int(args.mc_batch)
    )

    Xgen_tr = build_Xgen_quality(Xtr, rep_tr, mc_tr)
    Xgen_te = build_Xgen_quality(Xte, rep_te, mc_te)
    print(f"[Tier1.4-RL] Xgen dims: train {Xgen_tr.shape} test {Xgen_te.shape} | mc_samples={args.mc_samples}")

    # ---- DT edges ----
    K = int(args.k_bins)
    edges = make_time_bins_quantile(ttr, K=K)
    dt_horizons = parse_float_list(args.dt_horizons) or [0.25, 0.50, 0.75]
    dt_feat_dim = len(dt_horizons) + 2
    print(f"[Tier1.4-RL] DT feat dim={dt_feat_dim}")

    # ---- folds ----
    strata = stratify_event_time_bins(ttr, etr, n_bins=args.val_time_bins, min_per_stratum=args.val_min_per_stratum)
    folds = make_kfold_indices(strata, k=int(args.kfold), seed=args.seed)

    oof_coxX = np.zeros(len(Xtr), dtype=np.float32)
    oof_coxXmu = np.zeros(len(Xtr), dtype=np.float32)
    oof_coxXgen = np.zeros(len(Xtr), dtype=np.float32)
    oof_dt_feats = np.zeros((len(Xtr), dt_feat_dim), dtype=np.float32)

    fold_epochs = {"coxX": [], "coxXmu": [], "coxXgen": [], "dt": []}

    for f, (tr_idx, va_idx) in enumerate(folds, start=1):
        print(f"[Tier1.4-RL] Fold {f}/{args.kfold} | tr={len(tr_idx)} va={len(va_idx)}")

        Xtr_f, ttr_f, etr_f = Xtr[tr_idx], ttr[tr_idx], etr[tr_idx]
        Xva_f, tva_f, eva_f = Xtr[va_idx], ttr[va_idx], etr[va_idx]

        Xmu_tr_f, Xmu_va_f = Xmu_tr[tr_idx], Xmu_tr[va_idx]
        Xgen_tr_f, Xgen_va_f = Xgen_tr[tr_idx], Xgen_tr[va_idx]

        # Cox(X)
        coxX, epX, _ = train_cox_one_fold(
            Xtr_f, ttr_f, etr_f, Xva_f, tva_f, eva_f,
            device=device,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, wd=args.weight_decay,
            epochs=args.epochs_base, patience=args.patience_base,
            seed=args.seed + 1000 * f + 1,
            batch_size=args.batch_size,
        )
        fold_epochs["coxX"].append(epX)
        oof_coxX[va_idx] = predict_cox_risk(coxX, Xva_f, device=device)

        # Cox(X+mu)
        coxXmu, epXmu, _ = train_cox_one_fold(
            Xmu_tr_f, ttr_f, etr_f, Xmu_va_f, tva_f, eva_f,
            device=device,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, wd=args.weight_decay,
            epochs=args.epochs_base, patience=args.patience_base,
            seed=args.seed + 1000 * f + 2,
            batch_size=args.batch_size,
        )
        fold_epochs["coxXmu"].append(epXmu)
        oof_coxXmu[va_idx] = predict_cox_risk(coxXmu, Xmu_va_f, device=device)

        # Cox(Xgen)
        coxXgen, epXgen, _ = train_cox_one_fold(
            Xgen_tr_f, ttr_f, etr_f, Xgen_va_f, tva_f, eva_f,
            device=device,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, wd=args.weight_decay,
            epochs=args.epochs_base, patience=args.patience_base,
            seed=args.seed + 1000 * f + 4,
            batch_size=args.batch_size,
        )
        fold_epochs["coxXgen"].append(epXgen)
        oof_coxXgen[va_idx] = predict_cox_risk(coxXgen, Xgen_va_f, device=device)

        # DT on Xmu
        dtm, epDT, _ = train_dt_one_fold(
            Xmu_tr_f, ttr_f, etr_f, Xmu_va_f, tva_f, eva_f,
            device=device,
            K=K, edges=edges,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, wd=args.weight_decay,
            epochs=args.epochs_base, patience=args.patience_base,
            seed=args.seed + 1000 * f + 3,
            batch_size=args.batch_size,
            dt_horizons=dt_horizons,
        )
        fold_epochs["dt"].append(epDT)
        logits_va = dt_predict_logits(dtm, Xmu_va_f, device=device)
        S_va = dt_survival_from_logits(logits_va)
        oof_dt_feats[va_idx, :] = dt_features_from_survival(S_va, dt_horizons)

    # ---- base OOF CIs ----
    ci_coxX = concordance_index(ttr, etr, oof_coxX)
    ci_coxXmu = concordance_index(ttr, etr, oof_coxXmu)
    ci_coxXgen = concordance_index(ttr, etr, oof_coxXgen)
    dt_avgRisk = oof_dt_feats[:, len(dt_horizons)]
    ci_dt = concordance_index(ttr, etr, dt_avgRisk)
    print(
        f"[Tier1.4-RL] OOF base CIs: CoxX={ci_coxX:.4f} CoxXmu={ci_coxXmu:.4f} "
        f"CoxXgen={ci_coxXgen:.4f} DT(avgRisk)={ci_dt:.4f}"
    )

    # ---- stack + z-score ----
    X_stack_oof = np.concatenate(
        [oof_coxX[:, None], oof_coxXmu[:, None], oof_coxXgen[:, None], oof_dt_feats],
        axis=1
    ).astype(np.float32)
    z_mu, z_sd = zscore_fit(X_stack_oof)
    X_stack_oof_z = zscore_apply(X_stack_oof, z_mu, z_sd).astype(np.float32)

    # ---- train rank-linear meta on OOF stack ----
    wd_grid = parse_wd_grid(args.wd_grid)
    ipcw = bool(args.ipcw)

    best_meta, best_vci, best_ep, best_wd = None, -1.0, 0, None
    for wd in wd_grid:
        m, vci, ep = train_rank_linear(
            X_meta=X_stack_oof_z,
            t=ttr, e=etr,
            device=device,
            epochs=args.epochs_meta,
            patience=args.patience_meta,
            lr=args.lr_meta,
            wd=float(wd),
            max_pairs=int(args.max_pairs),
            seed=args.seed + 777,
            ipcw=ipcw,
            ipcw_cap=float(args.ipcw_cap),
            opt_name=args.meta_opt,
            lbfgs_max_iter=int(args.lbfgs_max_iter),
            val_time_bins=int(args.val_time_bins),
            val_min_per_stratum=int(args.val_min_per_stratum),
        )
        if vci > best_vci + 1e-5:
            best_meta, best_vci, best_ep, best_wd = m, float(vci), int(ep), float(wd)

    assert best_meta is not None
    print(f"[Tier1.4-RL] Meta: best val CI={best_vci:.4f} ep={best_ep} wd={best_wd}")

    oof_meta = predict_linear(best_meta, X_stack_oof_z, device=device)
    ci_oof_stack = concordance_index(ttr, etr, oof_meta)
    print(f"[Tier1.4-RL] OOF(stack+GenAI) C-index train={ci_oof_stack:.4f}")

    # ---- Train full base models using median epochs ----
    med_ep_coxX = int(np.median(fold_epochs["coxX"]))
    med_ep_coxXmu = int(np.median(fold_epochs["coxXmu"]))
    med_ep_coxXgen = int(np.median(fold_epochs["coxXgen"]))
    med_ep_dt = int(np.median(fold_epochs["dt"]))
    print(f"[Tier1.4-RL] Median fold epochs: CoxX={med_ep_coxX} CoxXmu={med_ep_coxXmu} CoxXgen={med_ep_coxXgen} DT={med_ep_dt}")

    dummy_n = min(512, len(Xtr))

    coxX_full, _, _ = train_cox_one_fold(
        Xtr, ttr, etr,
        Xtr[:dummy_n], ttr[:dummy_n], etr[:dummy_n],
        device=device,
        hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
        lr=args.lr_base, wd=args.weight_decay,
        epochs=med_ep_coxX, patience=max(1, med_ep_coxX),
        seed=args.seed + 9001,
        batch_size=args.batch_size,
    )

    coxXmu_full, _, _ = train_cox_one_fold(
        Xmu_tr, ttr, etr,
        Xmu_tr[:dummy_n], ttr[:dummy_n], etr[:dummy_n],
        device=device,
        hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
        lr=args.lr_base, wd=args.weight_decay,
        epochs=med_ep_coxXmu, patience=max(1, med_ep_coxXmu),
        seed=args.seed + 9002,
        batch_size=args.batch_size,
    )

    coxXgen_full, _, _ = train_cox_one_fold(
        Xgen_tr, ttr, etr,
        Xgen_tr[:dummy_n], ttr[:dummy_n], etr[:dummy_n],
        device=device,
        hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
        lr=args.lr_base, wd=args.weight_decay,
        epochs=med_ep_coxXgen, patience=max(1, med_ep_coxXgen),
        seed=args.seed + 9004,
        batch_size=args.batch_size,
    )

    dt_full, _, _ = train_dt_one_fold(
        Xmu_tr, ttr, etr,
        Xmu_tr[:dummy_n], ttr[:dummy_n], etr[:dummy_n],
        device=device,
        K=K, edges=edges,
        hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
        lr=args.lr_base, wd=args.weight_decay,
        epochs=med_ep_dt, patience=max(1, med_ep_dt),
        seed=args.seed + 9003,
        batch_size=args.batch_size,
        dt_horizons=dt_horizons,
    )

    te_coxX = predict_cox_risk(coxX_full, Xte, device=device)
    te_coxXmu = predict_cox_risk(coxXmu_full, Xmu_te, device=device)
    te_coxXgen = predict_cox_risk(coxXgen_full, Xgen_te, device=device)

    te_logits = dt_predict_logits(dt_full, Xmu_te, device=device)
    te_S = dt_survival_from_logits(te_logits)
    te_dt_feats = dt_features_from_survival(te_S, dt_horizons)

    X_stack_te = np.concatenate(
        [te_coxX[:, None], te_coxXmu[:, None], te_coxXgen[:, None], te_dt_feats],
        axis=1
    ).astype(np.float32)
    X_stack_te_z = zscore_apply(X_stack_te, z_mu, z_sd).astype(np.float32)

    te_meta = predict_linear(best_meta, X_stack_te_z, device=device)
    ci_test = concordance_index(tte, ete, te_meta)
    print(f"[Tier1.4-RL] TEST(stack+GenAI) C-index={ci_test:.4f}")

    # ---- save ----
    out_dir = Path("Output")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.save_tag}" if args.save_tag else ""
    oof_path = out_dir / f"tier1_4_ranklinear_genai_oof{tag}.npz"
    metrics_path = out_dir / f"tier1_4_ranklinear_genai_metrics{tag}.json"

    np.savez_compressed(
        oof_path,
        oof_coxX=oof_coxX,
        oof_coxXmu=oof_coxXmu,
        oof_coxXgen=oof_coxXgen,
        oof_dt_feats=oof_dt_feats,
        X_stack_oof=X_stack_oof,
        X_stack_oof_z=X_stack_oof_z,
        z_mu=z_mu,
        z_sd=z_sd,
        oof_meta=oof_meta,
        te_meta=te_meta,
        ttr=ttr,
        etr=etr,
        tte=tte,
        ete=ete,
        dt_edges=edges,
        mc_samples=int(args.mc_samples),
    )
    print(f"[Tier1.4-RL] Saved OOF npz: {oof_path}")

    metrics = {
        "seed": int(args.seed),
        "kfold": int(args.kfold),
        "val_time_bins": int(args.val_time_bins),
        "val_min_per_stratum": int(args.val_min_per_stratum),
        "k_bins": int(args.k_bins),
        "dt_horizons": dt_horizons,
        "mc_samples": int(args.mc_samples),
        "base_oof_cindex": {
            "coxX": float(ci_coxX),
            "coxXmu": float(ci_coxXmu),
            "coxXgen": float(ci_coxXgen),
            "dt_avgRisk": float(ci_dt),
        },
        "meta": {
            "best_val_ci": float(best_vci),
            "best_epoch": int(best_ep),
            "best_wd": float(best_wd) if best_wd is not None else None,
            "opt": args.meta_opt,
            "lr_meta": float(args.lr_meta),
            "wd_grid": parse_wd_grid(args.wd_grid),
            "max_pairs": int(args.max_pairs),
            "ipcw": bool(args.ipcw),
            "ipcw_cap": float(args.ipcw_cap),
        },
        "oof_cindex_train_stack": float(ci_oof_stack),
        "test_cindex_stack": float(ci_test),
        "fold_epochs_median": {
            "coxX": int(np.median(fold_epochs["coxX"])),
            "coxXmu": int(np.median(fold_epochs["coxXmu"])),
            "coxXgen": int(np.median(fold_epochs["coxXgen"])),
            "dt": int(np.median(fold_epochs["dt"])),
        },
        "ckpt": args.ckpt,
        "cvae_meta": cvae_meta,
        "genai_features": {
            "Xgen_formula": "[X, mu, sigma_mean, sigma_std, kl, recon_mse, recon_mae, mc_z_std_mean, mc_z_iqr_mean]",
            "Xgen_dim_train": int(Xgen_tr.shape[1]),
        },
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Tier1.4-RL] Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
