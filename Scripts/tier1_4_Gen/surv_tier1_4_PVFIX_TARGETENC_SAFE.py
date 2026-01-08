#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
surv_tier1_4_PVFIX_TARGETENC_SAFE.py

Tier1.4 SAFE (no time-at-inference leakage) + Target Encoding (fold-safe) for categoricals.

Starts from your working PV-FIX pipeline (bagged test preds + standardized RankLinear meta),
and adds a NEW base learner:

  - XGB AFT on [Xgen + TargetEnc(categoricals)]

TargetEnc features are computed STRICTLY within each training fold and applied to:
  - that fold's validation split
  - the held-out test set (via fold-bagging)

Encodings (per categorical column):
  - smoothed event rate  P(E=1 | cat)
  - smoothed KM survival at tau  S(tau | cat)
  - log1p(count(cat))  (regularizer for rare levels)

Leakage-free:
  - No use of survival time T at inference.
  - TargetEnc uses outcomes only from the fold’s training subset (never from val/test).

Usage example:
python Scripts/tier1_4_Gen/surv_tier1_4_PVFIX_TARGETENC_SAFE.py \
  --device cuda \
  --project_root . \
  --ckpt Output/cvae_surv_weibull_pretrain.pth \
  --kfold 5 \
  --mc_samples 20 \
  --pv_tau_months 60 \
  --te_tau_months 60 \
  --seed 0 \
  --save_tag TIER1_4_PVFIX_TE_seed0
"""

import os
import sys
import json
import argparse
import random
import importlib
import inspect
import pathlib
import importlib.util
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from types import SimpleNamespace

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import xgboost as xgb


# =========================
# Utilities
# =========================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def cindex(t: np.ndarray, e: np.ndarray, r: np.ndarray) -> float:
    """Simple O(N^2) C-index."""
    t = t.reshape(-1)
    e = e.reshape(-1).astype(bool)
    r = r.reshape(-1)
    conc = tie = comp = 0.0
    n = len(t)
    for i in range(n):
        if not e[i]:
            continue
        ti = t[i]
        ri = r[i]
        for j in range(n):
            if ti < t[j]:
                comp += 1.0
                if ri > r[j]:
                    conc += 1.0
                elif ri == r[j]:
                    tie += 1.0
    return 0.5 if comp == 0 else (conc + 0.5 * tie) / comp


def paired_bootstrap_delta_cindex(
    t: np.ndarray, e: np.ndarray,
    pred_A: np.ndarray, pred_B: np.ndarray,
    B: int = 2000, seed: int = 0
) -> dict:
    """Paired bootstrap on patients: delta = C(A)-C(B)."""
    rng = np.random.RandomState(seed)
    n = len(t)
    deltas = np.zeros(B, dtype=np.float64)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        ci_A = cindex(t[idx], e[idx], pred_A[idx])
        ci_B = cindex(t[idx], e[idx], pred_B[idx])
        deltas[b] = ci_A - ci_B

    mean_delta = float(deltas.mean())
    lo = float(np.quantile(deltas, 0.025))
    hi = float(np.quantile(deltas, 0.975))

    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "B": int(B),
        "mean_delta": mean_delta,
        "ci95": [lo, hi],
        "p_two_sided": p_two,
        "p_pos": p_pos,
        "p_neg": p_neg,
    }


def standardize_train_apply(X_tr: np.ndarray, X_va: np.ndarray):
    """Standardize columns using train stats only."""
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = X_tr.std(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return ((X_tr - mu) / sd).astype(np.float32), ((X_va - mu) / sd).astype(np.float32), (mu, sd)


def standardize_apply(X: np.ndarray, mu_sd):
    mu, sd = mu_sd
    return ((X - mu) / sd).astype(np.float32)


# =========================
# Robust SEER CSV prep
# (keeps raw categoricals for TargetEnc)
# =========================

def _normalize_colname(c: str) -> str:
    c2 = str(c).strip()
    c2 = " ".join(c2.split())
    c2 = c2.replace(" _", "_").replace("_ ", "_")
    c2 = c2.replace(" ", "_")
    while "__" in c2:
        c2 = c2.replace("__", "_")
    c2 = c2.strip("_")
    return c2


def _coerce_numeric_series(s: pd.Series) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    if out.notna().sum() == 0 and s.dtype == object:
        ss = s.astype(str).str.strip()
        ss = ss.str.replace(",", "", regex=False)
        ss = ss.str.replace(r"[^0-9.\-]+", "", regex=True)
        out = pd.to_numeric(ss, errors="coerce")
    return out


def _coerce_event_series(s: pd.Series) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    if out.notna().sum() > 0:
        return out
    ss = s.astype(str).str.strip().str.lower()
    mapping_1 = {"dead", "deceased", "event", "yes", "y", "true", "t", "1", "died"}
    mapping_0 = {"alive", "censored", "no", "n", "false", "f", "0"}
    ev = pd.Series(np.nan, index=s.index, dtype="float32")
    ev[ss.isin(mapping_1)] = 1.0
    ev[ss.isin(mapping_0)] = 0.0
    return ev


def _align_feature_matrix(X: np.ndarray, feat_names: List[str], target_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    df = pd.DataFrame(X, columns=feat_names)
    missing = [c for c in target_names if c not in df.columns]
    for c in missing:
        df[c] = 0.0
    df = df.reindex(columns=target_names, fill_value=0.0)
    return df.values.astype(np.float32, copy=False), list(df.columns)


@dataclass
class PreparedData:
    X: np.ndarray
    t: np.ndarray
    e: np.ndarray
    feat_names: List[str]
    df_cat: pd.DataFrame
    cat_cols: List[str]


def load_and_prepare_seer_with_cats(csv_path: str, verbose: bool = True) -> PreparedData:
    df = pd.read_csv(csv_path)

    if verbose:
        print(f"[data_prep] Reading data from: {csv_path}")
        print(f"[data_prep] Raw columns: {list(df.columns)}")

    drop_cols = [c for c in df.columns if "Unnamed" in str(c)]
    if drop_cols:
        if verbose:
            print(f"[data_prep] Dropping columns: {drop_cols}")
        df = df.drop(columns=drop_cols)

    df = df.rename(columns={c: _normalize_colname(c) for c in df.columns})
    if verbose:
        print(f"[data_prep] Normalized columns: {list(df.columns)}")

    time_col = "Survival_Months"
    event_col = "Status"
    if time_col not in df.columns or event_col not in df.columns:
        raise RuntimeError(f"Missing required columns after normalization. Need {time_col} and {event_col}.")

    if "Reginol_Node_Positive" in df.columns and "Regional_Node_Positive" not in df.columns:
        df = df.rename(columns={"Reginol_Node_Positive": "Regional_Node_Positive"})
    if "Reginol_Node_Examined" in df.columns and "Regional_Node_Examined" not in df.columns:
        df = df.rename(columns={"Reginol_Node_Examined": "Regional_Node_Examined"})

    df[time_col] = _coerce_numeric_series(df[time_col])
    df[event_col] = _coerce_event_series(df[event_col])

    n0 = len(df)
    df = df.dropna(subset=[time_col, event_col])
    if verbose:
        print(f"[data_prep] After dropping NA in key cols: {df.shape} (was {n0})")

    forced_numeric = ["Age", "Tumor_Size", "Regional_Node_Examined", "Regional_Node_Positive"]
    for c in forced_numeric:
        if c in df.columns:
            df[c] = _coerce_numeric_series(df[c])

    feat_cols = [c for c in df.columns if c not in [time_col, event_col]]
    df = df.dropna(subset=feat_cols)
    if len(df) == 0:
        raise RuntimeError("After dropping NA in feature columns, no rows remain. Consider imputing.")

    numeric_cols, categorical_cols = [], []
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
        else:
            categorical_cols.append(c)

    for c in forced_numeric:
        if c in df.columns and c not in numeric_cols:
            numeric_cols.append(c)
        if c in categorical_cols:
            categorical_cols.remove(c)

    if verbose:
        print(f"[data_prep] Numeric cols: {numeric_cols}")
        print(f"[data_prep] Categorical cols: {categorical_cols}")

    # Keep raw categoricals (normalized strings)
    df_cat = df[categorical_cols].astype(str).apply(lambda s: s.str.strip()).copy()

    # One-hot + scaled numerics (NOTE: matches your canonical approach; scaler fit on full DF)
    X_cat = pd.get_dummies(df_cat, drop_first=False) if categorical_cols else None

    if numeric_cols:
        X_num = df[numeric_cols].astype(np.float32).copy()
        scaler = StandardScaler()
        X_num_scaled = scaler.fit_transform(X_num.values).astype(np.float32)
    else:
        X_num = None
        X_num_scaled = None

    if X_cat is None and X_num_scaled is not None:
        X = X_num_scaled
        feat_names = list(X_num.columns)
    elif X_num_scaled is None and X_cat is not None:
        X = X_cat.values.astype(np.float32)
        feat_names = list(X_cat.columns)
    else:
        X = np.concatenate([X_num_scaled, X_cat.values.astype(np.float32)], axis=1).astype(np.float32)
        feat_names = list(X_num.columns) + list(X_cat.columns)

    t = df[time_col].values.astype(np.float32)
    e = (df[event_col].values.astype(np.float32) > 0.5).astype(np.float32)

    if verbose:
        print(f"[data_prep] Encoded feature matrix shape: {X.shape}")

    return PreparedData(X=X, t=t, e=e, feat_names=feat_names, df_cat=df_cat, cat_cols=categorical_cols)


def train_test_split_fixed_indices(n: int, test_frac=0.20, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_te = int(round(n * test_frac))
    te_idx = idx[:n_te]
    tr_idx = idx[n_te:]
    return tr_idx, te_idx


# =========================
# CVAE loader + GenAI features
# =========================

@dataclass
class CVAEOutputs:
    z_mu: np.ndarray
    z_sd: np.ndarray


def _safe_to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _iter_py_files(project_root: str):
    root = pathlib.Path(project_root).resolve()
    skip = {".venv", "venv", "__pycache__", ".git", ".mypy_cache", ".pytest_cache", "Output", "Data"}
    for p in root.rglob("*.py"):
        parts = set(p.parts)
        if any(s in parts for s in skip):
            continue
        yield p


def _file_defines_class(py_path: pathlib.Path, class_name: str) -> bool:
    try:
        txt = py_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False
    return (f"class {class_name}" in txt)


def _import_class_from_file(py_path: pathlib.Path, class_name: str, project_root: str, verbose: bool = False):
    root = pathlib.Path(project_root).resolve()
    py_path = py_path.resolve()

    pr = str(root)
    if pr not in sys.path:
        sys.path.insert(0, pr)

    # Strategy A: dotted import
    try:
        rel = py_path.relative_to(root).with_suffix("")
        mod_name = ".".join(rel.parts)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, class_name, None)
        if cls is not None:
            return cls
    except Exception as ex:
        if verbose:
            print(f"[Tier1.4] Import-by-module failed for {py_path}: {type(ex).__name__}: {ex}")

    # Strategy B: import by file
    try:
        mod_name = f"_dyn_{py_path.stem}_{abs(hash(str(py_path)))}"
        spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
        return getattr(mod, class_name, None)
    except Exception as ex:
        if verbose:
            print(f"[Tier1.4] Import-by-file failed for {py_path}: {type(ex).__name__}: {ex}")
        return None


def find_and_import_class(project_root: str, class_name: str, verbose: bool = True) -> List[type]:
    hits = []
    for py in _iter_py_files(project_root):
        if _file_defines_class(py, class_name):
            hits.append(py)

    if verbose:
        print(f"[Tier1.4] Dynamic scan hits for {class_name}: {len(hits)}")
        if hits:
            print(f"[Tier1.4] Example hit: {str(hits[0])}")

    found = []
    for py in hits:
        cls = _import_class_from_file(py, class_name, project_root=project_root, verbose=verbose)
        if cls is not None:
            found.append(cls)
    return found


def _cfg_to_namespace(cfg_raw):
    if cfg_raw is None:
        cfg = SimpleNamespace()
    elif isinstance(cfg_raw, dict):
        cfg = SimpleNamespace(**cfg_raw)
    else:
        cfg = cfg_raw
    defaults = {
        "latent_dim": 16,
        "hidden_dim": 128,
        "dropout": 0.1,
        "beta_kl": 1.0,
        "gamma_surv": 1.0,
        "recon_weight": 1.0,
    }
    for k, v in defaults.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def load_cvae_checkpoint(ckpt_path: str, device: torch.device, project_root: str, verbose=True):
    obj = torch.load(ckpt_path, map_location=device)

    if hasattr(obj, "forward") and callable(getattr(obj, "forward")):
        model = obj.to(device).eval()
        if verbose:
            print(f"[Tier1.4] Loaded CVAE model-object from {ckpt_path} | class={model.__class__.__name__}")
        return model, getattr(obj, "feature_columns", None)

    if not isinstance(obj, dict):
        raise RuntimeError(f"Unsupported checkpoint type: {type(obj)}")

    cfg_raw = obj.get("cfg", {})
    cfg = _cfg_to_namespace(cfg_raw)

    x_dim = obj.get("x_dim", None)
    feature_columns = obj.get("feature_columns", None)
    state_dict = obj.get("state_dict", None)

    if state_dict is None or not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint missing state_dict. Keys: {sorted(list(obj.keys()))}")
    if x_dim is None:
        raise RuntimeError(f"Checkpoint missing x_dim. Keys: {sorted(list(obj.keys()))}")

    class_name = "CVAESurvWeibull"
    classes = find_and_import_class(project_root, class_name, verbose=verbose)

    last_err = None
    tried = []

    for cls in classes:
        tried.append(f"{cls.__module__}.{cls.__name__}")
        try:
            sig = inspect.signature(cls.__init__)
            params = sig.parameters

            if "cfg" in params and "x_dim" in params:
                model = cls(cfg=cfg, x_dim=int(x_dim))
            elif "cfg" in params:
                model = cls(cfg=cfg)
            else:
                try:
                    model = cls(cfg, int(x_dim))
                except TypeError:
                    model = cls(int(x_dim), cfg)

            model.load_state_dict(state_dict, strict=False)
            model = model.to(device).eval()

            if verbose:
                print(f"[Tier1.4] Loaded CVAE via {cls.__module__}.{cls.__name__} | x_dim={int(x_dim)} | latent_dim={getattr(cfg,'latent_dim','?')}")
            return model, feature_columns

        except Exception as ex:
            last_err = ex
            if verbose:
                print(f"[Tier1.4] Instantiation failed for {cls.__module__}.{cls.__name__}: {type(ex).__name__}: {ex}")
            continue

    raise RuntimeError(
        "Checkpoint is a dict but could not instantiate any model class from it.\n"
        f"Checkpoint keys: {sorted(list(obj.keys()))}\n"
        f"cfg raw type: {type(cfg_raw)}\n"
        f"cfg keys: {sorted(list(cfg_raw.keys())) if isinstance(cfg_raw, dict) else 'n/a'}\n"
        f"Tried class names: ['{class_name}']\n"
        f"Num class candidates found: {len(classes)}\n"
        f"Tried instantiations: {tried}\n"
        f"Last error: {last_err}"
    )


@torch.no_grad()
def encode_latent(model, X: np.ndarray, device: torch.device) -> CVAEOutputs:
    x = torch.from_numpy(X).float().to(device)

    mu = None
    logvar = None
    sd = None

    if hasattr(model, "encode"):
        out = model.encode(x)
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            mu, logvar = out[0], out[1]
        elif isinstance(out, dict):
            mu = out.get("z_mu", None)
            logvar = out.get("z_logvar", None)
            sd = out.get("z_sd", None)

    if mu is None and hasattr(model, "encoder"):
        out = model.encoder(x)
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            mu, logvar = out[0], out[1]
        elif isinstance(out, dict):
            mu = out.get("z_mu", None)
            logvar = out.get("z_logvar", None)
            sd = out.get("z_sd", None)

    if mu is None:
        out = model(x)
        if isinstance(out, dict):
            mu = out.get("mu", None) or out.get("z_mu", None)
            logvar = out.get("logvar", None) or out.get("z_logvar", None)
            sd = out.get("z_sd", None)

    if mu is None:
        raise RuntimeError("Could not extract latent mean from CVAE.")

    if sd is None:
        if logvar is None:
            sd = torch.ones_like(mu) * 0.1
        else:
            sd = torch.exp(0.5 * logvar)

    return CVAEOutputs(
        z_mu=_safe_to_numpy(mu).astype(np.float32),
        z_sd=_safe_to_numpy(sd).astype(np.float32),
    )


def genai_features_from_latent(z_mu: np.ndarray, z_sd: np.ndarray, mc_samples: int, seed: int):
    """Returns [z_mu, z_sd, z_sample_mean, z_sample_std]."""
    rng = np.random.RandomState(seed)
    n, d = z_mu.shape
    eps = rng.randn(mc_samples, n, d).astype(np.float32)
    z_s = z_mu[None, :, :] + eps * z_sd[None, :, :]
    z_mean = z_s.mean(axis=0)
    z_std = z_s.std(axis=0)
    return np.concatenate([z_mu, z_sd, z_mean, z_std], axis=1).astype(np.float32)


# =========================
# Cox model (torch)
# =========================

class CoxPHNet(nn.Module):
    def __init__(self, x_dim: int, hidden: int = 256, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = x_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def cox_partial_loglik(risk: torch.Tensor, t: torch.Tensor, e: torch.Tensor):
    order = torch.argsort(t, descending=True)
    risk = risk[order]
    e = e[order]
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    pll = (risk - log_cumsum) * e
    denom = torch.clamp(e.sum(), min=1.0)
    return -pll.sum() / denom


def train_cox_one_fold(
    X_tr, t_tr, e_tr,
    X_va, t_va, e_va,
    device: torch.device,
    hidden=256, depth=3, dropout=0.10,
    lr=5e-4, weight_decay=1e-4,
    batch_size=256,
    epochs=200, patience=30
):
    model = CoxPHNet(X_tr.shape[1], hidden=hidden, depth=depth, dropout=dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr = torch.from_numpy(X_tr).float().to(device)
    ttr = torch.from_numpy(t_tr).float().to(device)
    etr = torch.from_numpy(e_tr).float().to(device)
    Xva = torch.from_numpy(X_va).float().to(device)

    best_ci = -1.0
    best_state = None
    bad = 0
    idx = np.arange(len(t_tr))

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        model.train()
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            xb = Xtr[b]
            tb = ttr[b]
            eb = etr[b]
            opt.zero_grad(set_to_none=True)
            r = model(xb)
            loss = cox_partial_loglik(r, tb, eb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            rva = model(Xva).detach().cpu().numpy().astype(np.float32)
        ci = cindex(t_va, e_va, rva)

        if ci > best_ci + 1e-5:
            best_ci = ci
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ep, best_ci


def predict_cox(model: nn.Module, X: np.ndarray, device: torch.device):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X).float().to(device)
        return model(x).detach().cpu().numpy().astype(np.float32)


# =========================
# XGBoost AFT (baseline + TE variant)
# =========================

def xgb_device_params(device_str: str):
    if device_str.lower() == "cuda":
        return {"device": "cuda", "tree_method": "hist"}
    return {"device": "cpu", "tree_method": "hist"}


def fit_xgb_aft(
    X_tr, t_tr, e_tr,
    X_va, t_va, e_va,
    device_str: str,
    max_depth=3, eta=0.03,
    rounds=4000, es=200,
    seed=0
):
    inf = 1e9
    lb_tr = t_tr.astype(np.float32).copy()
    ub_tr = t_tr.astype(np.float32).copy()
    ub_tr[e_tr < 0.5] = inf

    lb_va = t_va.astype(np.float32).copy()
    ub_va = t_va.astype(np.float32).copy()
    ub_va[e_va < 0.5] = inf

    dtr = xgb.DMatrix(X_tr)
    dtr.set_float_info("label_lower_bound", lb_tr)
    dtr.set_float_info("label_upper_bound", ub_tr)

    dva = xgb.DMatrix(X_va)
    dva.set_float_info("label_lower_bound", lb_va)
    dva.set_float_info("label_upper_bound", ub_va)

    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "logistic",
        "aft_loss_distribution_scale": 1.2,
        "max_depth": int(max_depth),
        "eta": float(eta),
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1.0,
        "reg_lambda": 1.0,
        "seed": int(seed),
        "verbosity": 0,
    }
    params.update(xgb_device_params(device_str))

    booster = xgb.train(
        params=params,
        dtrain=dtr,
        num_boost_round=int(rounds),
        evals=[(dtr, "train"), (dva, "valid")],
        early_stopping_rounds=int(es),
        verbose_eval=False,
    )
    best_it = booster.best_iteration if booster.best_iteration is not None else (booster.num_boosted_rounds() - 1)
    return booster, int(best_it)


def safe_predict_xgb(booster: xgb.Booster, X: np.ndarray, best_it: int):
    d = xgb.DMatrix(X)
    nrounds = booster.num_boosted_rounds()
    end = min(best_it + 1, nrounds)
    if end <= 0:
        end = nrounds
    return booster.predict(d, iteration_range=(0, end))


def predict_xgb_aft_risk(booster: xgb.Booster, X: np.ndarray, best_it: int):
    pred = safe_predict_xgb(booster, X, best_it).astype(np.float32)
    return (-pred).astype(np.float32)


# =========================
# RankLinear meta
# =========================

class RankLinear(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, X):
        return X @ self.w + self.b


def train_ranklinear_meta(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray,
    X_va: np.ndarray, t_va: np.ndarray, e_va: np.ndarray,
    device: torch.device,
    lr=2e-3, weight_decay=1e-4,
    epochs=600, patience=80,
    seed=0
):
    set_seed(seed)
    rng = np.random.RandomState(seed)

    d = X_tr.shape[1]
    model = RankLinear(d).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    idx_event = np.where(e_tr > 0.5)[0]
    pairs = []
    for i in idx_event:
        ti = t_tr[i]
        js = np.where(ti < t_tr)[0]
        if len(js) == 0:
            continue
        k = min(60, len(js))
        j_samp = rng.choice(js, size=k, replace=False)
        for j in j_samp:
            pairs.append((i, j))
    pairs = np.array(pairs, dtype=np.int64)
    if len(pairs) == 0:
        raise RuntimeError("No comparable pairs for ranking loss (check e/t).")

    Xtr = torch.from_numpy(X_tr).float().to(device)
    Xva = torch.from_numpy(X_va).float().to(device)

    best_ci = -1.0
    best_state = None
    bad = 0

    batch_pairs = 8192
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(pairs))
        for s in range(0, len(pairs), batch_pairs):
            b = perm[s:s + batch_pairs]
            ij = pairs[b]
            i = torch.from_numpy(ij[:, 0]).long().to(device)
            j = torch.from_numpy(ij[:, 1]).long().to(device)

            ri = model(Xtr[i])
            rj = model(Xtr[j])
            loss = torch.nn.functional.softplus(-(ri - rj)).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            rva = model(Xva).detach().cpu().numpy().astype(np.float32)
        ci = cindex(t_va, e_va, rva)

        if ci > best_ci + 1e-5:
            best_ci = ci
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ep, best_ci


def predict_ranklinear(model: nn.Module, X: np.ndarray, device: torch.device):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X).float().to(device)
        return model(x).detach().cpu().numpy().astype(np.float32)


# ============================================================
# SAFE DTHazard (fixed bins; X-only inference)
# ============================================================

def build_fixed_month_bins(max_months: int = 120):
    edges = np.arange(0, max_months + 1, dtype=np.float32)
    return edges


def time_to_bin_index(t_months: np.ndarray, edges: np.ndarray):
    b = np.searchsorted(edges[1:], t_months.astype(np.float32), side="right").astype(np.int64)
    b = np.clip(b, 0, len(edges) - 2)
    return b


def build_person_bin_data(X: np.ndarray, t: np.ndarray, e: np.ndarray, edges: np.ndarray):
    t = t.reshape(-1).astype(np.float32)
    e = e.reshape(-1).astype(np.float32)
    n = len(t)

    b = time_to_bin_index(t, edges)
    counts = (b + 1).astype(np.int64)
    M = int(counts.sum())

    X_exp = np.zeros((M, X.shape[1]), dtype=np.float32)
    bin_idx = np.zeros((M,), dtype=np.int64)
    y = np.zeros((M,), dtype=np.float32)

    row = 0
    for i in range(n):
        bi = int(b[i])
        m = bi + 1
        X_exp[row:row+m] = X[i]
        bin_idx[row:row+m] = np.arange(0, m, dtype=np.int64)
        y[row:row+m] = 0.0
        y[row + bi] = float(e[i] > 0.5)
        row += m

    return X_exp, bin_idx, y


class DTHazardNet(nn.Module):
    def __init__(self, x_dim: int, n_bins: int, emb_dim: int = 16, hidden: int = 256, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_bins = int(n_bins)
        self.emb = nn.Embedding(self.n_bins, emb_dim)

        d_in = x_dim + emb_dim
        layers = []
        d = d_in
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, X, bin_idx):
        z = self.emb(bin_idx)
        h = torch.cat([X, z], dim=1)
        logits = self.net(h).squeeze(-1)
        return logits


@torch.no_grad()
def dt_integrated_risk(model: nn.Module, X: np.ndarray, n_bins: int, device: torch.device, batch_size: int = 8192):
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    n = X.shape[0]
    risks = np.zeros(n, dtype=np.float32)

    for j in range(n_bins):
        bj = torch.full((n,), j, dtype=torch.long, device=device)
        out = []
        for s in range(0, n, batch_size):
            xb = X_t[s:s+batch_size]
            bb = bj[s:s+batch_size]
            logits = model(xb, bb)
            p = torch.sigmoid(logits)
            out.append(p.detach().cpu().numpy())
        pj = np.concatenate(out).astype(np.float32)
        risks += pj

    return risks


def train_dthazard_one_fold(
    X_tr, t_tr, e_tr,
    X_va, t_va, e_va,
    edges: np.ndarray,
    device: torch.device,
    emb_dim=16,
    hidden=256,
    depth=2,
    dropout=0.10,
    lr=5e-4,
    weight_decay=1e-4,
    epochs=40,
    patience=8,
    batch_size=4096,
    seed=0,
):
    set_seed(seed)
    n_bins = len(edges) - 1
    x_dim = X_tr.shape[1]

    Xexp_tr, bin_tr, y_tr = build_person_bin_data(X_tr, t_tr, e_tr, edges)

    Xexp_tr_t = torch.from_numpy(Xexp_tr).float().to(device)
    bin_tr_t = torch.from_numpy(bin_tr).long().to(device)
    y_tr_t = torch.from_numpy(y_tr).float().to(device)

    model = DTHazardNet(x_dim=x_dim, n_bins=n_bins, emb_dim=emb_dim, hidden=hidden, depth=depth, dropout=dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_ci = -1.0
    best_state = None
    bad = 0

    idx = np.arange(len(y_tr), dtype=np.int64)

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        model.train()

        for s in range(0, len(idx), batch_size):
            b = idx[s:s+batch_size]
            xb = Xexp_tr_t[b]
            bb = bin_tr_t[b]
            yb = y_tr_t[b]

            opt.zero_grad(set_to_none=True)
            logits = model(xb, bb)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        r_va = dt_integrated_risk(model, X_va, n_bins=n_bins, device=device, batch_size=8192)
        ci = cindex(t_va, e_va, r_va)

        if ci > best_ci + 1e-5:
            best_ci = ci
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ep, best_ci, n_bins


# ============================================================
# Pseudo-Value regression base learner (SAFE)
# ============================================================

def pseudo_values_survival_tau(t: np.ndarray, e: np.ndarray, tau: int) -> np.ndarray:
    """
    Pseudo-values for S(tau) using leave-one-out discrete KM.
    PV_i = n*S_full - (n-1)*S_-i
    Computed ONLY on training fold.
    """
    t = t.reshape(-1).astype(np.float32)
    e = e.reshape(-1).astype(np.float32)
    n = len(t)
    tau = int(tau)

    t_i = np.clip(np.rint(t).astype(np.int64), 0, tau)
    e_i = (e > 0.5)

    Y = np.zeros(tau + 1, dtype=np.int64)
    d = np.zeros(tau + 1, dtype=np.int64)
    for u in range(1, tau + 1):
        Y[u] = int(np.sum(t_i >= u))
        d[u] = int(np.sum((t_i == u) & e_i))

    S_full = 1.0
    for u in range(1, tau + 1):
        if Y[u] <= 0:
            break
        if d[u] > 0:
            S_full *= (1.0 - d[u] / Y[u])
    S_full = float(S_full)

    S_loo = np.ones(n, dtype=np.float32)
    for i in range(n):
        Si = 1.0
        ti = int(t_i[i])
        ei = bool(e_i[i])
        for u in range(1, tau + 1):
            Yu = Y[u] - (1 if ti >= u else 0)
            if Yu <= 0:
                break
            du = d[u] - (1 if (ei and ti == u) else 0)
            if du < 0:
                du = 0
            if du > 0:
                Si *= (1.0 - du / Yu)
        S_loo[i] = float(Si)

    pv = (n * S_full) - ((n - 1) * S_loo.astype(np.float64))
    pv = np.clip(pv, 0.0, 1.0).astype(np.float32)
    return pv


class PseudoValueRegressor(nn.Module):
    def __init__(self, x_dim: int, hidden: int = 256, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = x_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_pv_regressor_one_fold(
    X_tr, t_tr, e_tr,
    X_va, t_va, e_va,
    tau_months: int,
    device: torch.device,
    hidden=256, depth=3, dropout=0.10,
    lr=5e-4, weight_decay=1e-4,
    batch_size=256,
    epochs=200, patience=30,
    seed=0
):
    set_seed(seed)
    tau = int(tau_months)
    pv_tr = pseudo_values_survival_tau(t_tr, e_tr, tau=tau)

    model = PseudoValueRegressor(X_tr.shape[1], hidden=hidden, depth=depth, dropout=dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr = torch.from_numpy(X_tr).float().to(device)
    ytr = torch.from_numpy(pv_tr).float().to(device)
    Xva = torch.from_numpy(X_va).float().to(device)

    best_ci = -1.0
    best_state = None
    bad = 0
    idx = np.arange(len(X_tr), dtype=np.int64)

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        model.train()
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            xb = Xtr[b]
            yb = ytr[b]
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = torch.nn.functional.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            predS = model(Xva).detach().cpu().numpy().astype(np.float32)
        predS = np.clip(predS, 0.0, 1.0)
        risk_va = (1.0 - predS).astype(np.float32)
        ci = cindex(t_va, e_va, risk_va)

        if ci > best_ci + 1e-5:
            best_ci = ci
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ep, best_ci


def predict_pv_risk(model: nn.Module, X: np.ndarray, device: torch.device):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X).float().to(device)
        predS = model(x).detach().cpu().numpy().astype(np.float32)
    predS = np.clip(predS, 0.0, 1.0)
    return (1.0 - predS).astype(np.float32)


# ============================================================
# Fold-safe Target Encoding for Survival (Tier-1)
# ============================================================

def km_survival_at_tau(t: np.ndarray, e: np.ndarray, tau: int) -> float:
    """
    Kaplan-Meier estimate S(tau) using only given subset.
    Discretize by months (integer) for stability on SEER.
    """
    tau = int(tau)
    t_i = np.clip(np.rint(t.reshape(-1)).astype(np.int64), 0, tau)
    e_i = (e.reshape(-1) > 0.5)

    # risk set & events per month
    Y = np.zeros(tau + 1, dtype=np.int64)
    d = np.zeros(tau + 1, dtype=np.int64)
    for u in range(1, tau + 1):
        Y[u] = int(np.sum(t_i >= u))
        d[u] = int(np.sum((t_i == u) & e_i))

    S = 1.0
    for u in range(1, tau + 1):
        if Y[u] <= 0:
            break
        if d[u] > 0:
            S *= (1.0 - d[u] / Y[u])
    return float(S)


def build_target_encodings_fold(
    df_cat_tr: pd.DataFrame,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    df_cat_apply: pd.DataFrame,
    tau_months: int,
    alpha: float = 50.0,
) -> np.ndarray:
    """
    Build TE matrix for df_cat_apply using stats computed ONLY from df_cat_tr outcomes.
    Outputs columns in fixed order:
      for each cat col c:
        te_event_c, te_km_c, te_logcnt_c
    """
    tau = int(tau_months)
    e_tr = e_tr.reshape(-1).astype(np.float32)
    t_tr = t_tr.reshape(-1).astype(np.float32)

    global_event = float(e_tr.mean()) if len(e_tr) else 0.0
    global_km = km_survival_at_tau(t_tr, e_tr, tau=tau) if len(e_tr) else 0.5

    out_cols = []
    for c in df_cat_tr.columns:
        s_tr = df_cat_tr[c].astype(str).fillna("").values
        s_ap = df_cat_apply[c].astype(str).fillna("").values

        # counts and event sums by category
        # (use pandas groupby for correctness)
        tmp = pd.DataFrame({"cat": s_tr, "e": e_tr, "t": t_tr})
        gb = tmp.groupby("cat", sort=False)

        cnt = gb.size().to_dict()
        sum_e = gb["e"].sum().to_dict()

        # KM by category at tau
        km_map: Dict[str, float] = {}
        for k, g in gb:
            km_map[str(k)] = km_survival_at_tau(g["t"].values.astype(np.float32), g["e"].values.astype(np.float32), tau=tau)

        # apply encoding
        te_event = np.empty(len(s_ap), dtype=np.float32)
        te_km = np.empty(len(s_ap), dtype=np.float32)
        te_lcnt = np.empty(len(s_ap), dtype=np.float32)

        for i, key in enumerate(s_ap):
            key = str(key)
            n_k = float(cnt.get(key, 0.0))
            se_k = float(sum_e.get(key, 0.0))
            km_k = float(km_map.get(key, global_km))

            # smoothing toward global prior
            te_event[i] = float((se_k + alpha * global_event) / (n_k + alpha)) if (n_k + alpha) > 0 else global_event
            te_km[i] = float((n_k * km_k + alpha * global_km) / (n_k + alpha)) if (n_k + alpha) > 0 else global_km
            te_lcnt[i] = float(np.log1p(n_k))

        out_cols.append(te_event.reshape(-1, 1))
        out_cols.append(te_km.reshape(-1, 1))
        out_cols.append(te_lcnt.reshape(-1, 1))

    return np.concatenate(out_cols, axis=1).astype(np.float32)


# =========================
# Main
# =========================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--kfold", type=int, default=5)

    ap.add_argument("--hidden_base", type=int, default=256)
    ap.add_argument("--depth_base", type=int, default=3)
    ap.add_argument("--dropout_base", type=float, default=0.10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs_base", type=int, default=200)
    ap.add_argument("--patience_base", type=int, default=30)
    ap.add_argument("--lr_base", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--mc_samples", type=int, default=20)

    ap.add_argument("--xgb_max_depth", type=int, default=3)
    ap.add_argument("--xgb_eta", type=float, default=0.03)
    ap.add_argument("--xgb_rounds", type=int, default=4000)
    ap.add_argument("--xgb_es", type=int, default=200)

    ap.add_argument("--epochs_meta", type=int, default=600)
    ap.add_argument("--patience_meta", type=int, default=80)
    ap.add_argument("--lr_meta", type=float, default=2e-3)
    ap.add_argument("--wd_meta_grid", type=str, default="1e-4,1e-3,1e-2,1e-1")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_tag", type=str, required=True)

    # GenAI ablations
    ap.add_argument("--ablate_no_genai", action="store_true")
    ap.add_argument("--ablate_no_mc", action="store_true")
    ap.add_argument("--ablate_no_zsd", action="store_true")

    # Meta ablation
    ap.add_argument("--ablate_no_meta", action="store_true")
    ap.add_argument("--no_meta_strategy", type=str, default="meanrank", choices=["meanrank", "bestbase"])

    # Bootstrap
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--bootstrap_B", type=int, default=2000)

    # SAFE DTHazard
    ap.add_argument("--dt_hazard_max_months", type=int, default=120)
    ap.add_argument("--dt_hazard_emb_dim", type=int, default=16)
    ap.add_argument("--dt_hazard_hidden", type=int, default=256)
    ap.add_argument("--dt_hazard_depth", type=int, default=2)
    ap.add_argument("--dt_hazard_epochs", type=int, default=40)
    ap.add_argument("--dt_hazard_patience", type=int, default=8)

    # PV and TargetEnc horizons
    ap.add_argument("--pv_tau_months", type=int, default=60)
    ap.add_argument("--te_tau_months", type=int, default=60)
    ap.add_argument("--te_alpha", type=float, default=50.0)

    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"[Tier1.4+PV+TE] device={args.device} | torch_device={device.type} | xgb={xgb.__version__} | tree_method={xgb_device_params(args.device)['tree_method']}")

    data_path = os.path.join(args.project_root, "Data", "SEERBreastCancerDataset.csv")
    out_dir = os.path.join(args.project_root, "Output")
    ensure_dir(out_dir)

    # Load data with raw categoricals preserved
    prep = load_and_prepare_seer_with_cats(data_path, verbose=True)
    X_raw, t, e, feat_names = prep.X, prep.t, prep.e, prep.feat_names
    df_cat_all, cat_cols = prep.df_cat, prep.cat_cols

    # Load CVAE + schema
    ckpt_path = os.path.join(args.project_root, args.ckpt)
    cvae, ckpt_feature_cols = load_cvae_checkpoint(ckpt_path, device=device, project_root=args.project_root, verbose=True)

    # Align schema for CVAE (and all downstream models)
    if ckpt_feature_cols is not None:
        X, feat_names = _align_feature_matrix(X_raw, feat_names, list(ckpt_feature_cols))
    else:
        X = X_raw

    # Fixed split indices (consistent with your previous experiments)
    tr_idx, te_idx = train_test_split_fixed_indices(len(t), test_frac=0.20, seed=0)
    Xtr, ttr, etr = X[tr_idx], t[tr_idx], e[tr_idx]
    Xte, tte, ete = X[te_idx], t[te_idx], e[te_idx]
    df_cat_tr_all = df_cat_all.iloc[tr_idx].reset_index(drop=True)
    df_cat_te_all = df_cat_all.iloc[te_idx].reset_index(drop=True)

    print(f"[Tier1.4+PV+TE] Train={len(ttr)} Test={len(tte)} | events train/test={int(etr.sum())}/{int(ete.sum())}")

    # Encode latent
    z_tr = encode_latent(cvae, Xtr, device)
    z_te = encode_latent(cvae, Xte, device)

    # Build GenAI features
    genai_mode = "full_genai"
    if args.ablate_no_genai:
        Xgen_tr = Xtr.astype(np.float32, copy=False)
        Xgen_te = Xte.astype(np.float32, copy=False)
        genai_mode = "no_genai"
        print("[Tier1.4+PV+TE] GenAI disabled: Xgen = X")
    else:
        z_mu_tr, z_sd_tr = z_tr.z_mu, z_tr.z_sd
        z_mu_te, z_sd_te = z_te.z_mu, z_te.z_sd

        if args.ablate_no_mc:
            parts_tr = [z_mu_tr]
            parts_te = [z_mu_te]
            if not args.ablate_no_zsd:
                parts_tr.append(z_sd_tr)
                parts_te.append(z_sd_te)
                genai_mode = "zmu_zsd"
            else:
                genai_mode = "zmu_only"
            Xz_tr = np.concatenate(parts_tr, axis=1).astype(np.float32)
            Xz_te = np.concatenate(parts_te, axis=1).astype(np.float32)
            print(f"[Tier1.4+PV+TE] GenAI no-MC: {genai_mode}")
        else:
            Xz_tr_full = genai_features_from_latent(z_mu_tr, z_sd_tr, mc_samples=args.mc_samples, seed=args.seed)
            Xz_te_full = genai_features_from_latent(z_mu_te, z_sd_te, mc_samples=args.mc_samples, seed=args.seed + 1337)
            if args.ablate_no_zsd:
                d = z_mu_tr.shape[1]
                Xz_tr = np.concatenate([Xz_tr_full[:, :d], Xz_tr_full[:, 2*d:]], axis=1).astype(np.float32)
                Xz_te = np.concatenate([Xz_te_full[:, :d], Xz_te_full[:, 2*d:]], axis=1).astype(np.float32)
                genai_mode = "zmu_mcmean_mcstd"
                print("[Tier1.4+PV+TE] GenAI dropped z_sd")
            else:
                Xz_tr = Xz_tr_full
                Xz_te = Xz_te_full
                genai_mode = "full_genai"
                print("[Tier1.4+PV+TE] GenAI full (z_mu+z_sd+MC stats)")

        Xgen_tr = np.concatenate([Xtr, Xz_tr], axis=1).astype(np.float32)
        Xgen_te = np.concatenate([Xte, Xz_te], axis=1).astype(np.float32)

    print(f"[Tier1.4+PV+TE] Xgen dims: train {Xgen_tr.shape} test {Xgen_te.shape} | genai_mode={genai_mode} | mc_samples={args.mc_samples}")
    print(f"[Tier1.4+PV+TE] PV tau={int(args.pv_tau_months)} | TE tau={int(args.te_tau_months)} | TE alpha={float(args.te_alpha)}")

    # DTHazard bins
    edges_h = build_fixed_month_bins(max_months=args.dt_hazard_max_months)
    n_bins_h = len(edges_h) - 1
    print(f"[Tier1.4+PV+TE] DTHazard fixed bins: K={n_bins_h} (0..{args.dt_hazard_max_months} months)")

    # OOF + BAGGED TEST predictions
    kf = KFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)

    oof_coxX = np.zeros(len(ttr), dtype=np.float32)
    oof_coxXmu = np.zeros(len(ttr), dtype=np.float32)
    oof_xgbaft = np.zeros(len(ttr), dtype=np.float32)
    oof_dthazard = np.zeros(len(ttr), dtype=np.float32)
    oof_pv = np.zeros(len(ttr), dtype=np.float32)
    oof_xgbaft_te = np.zeros(len(ttr), dtype=np.float32)

    te_coxX_sum = np.zeros(len(tte), dtype=np.float32)
    te_coxXmu_sum = np.zeros(len(tte), dtype=np.float32)
    te_xgbaft_sum = np.zeros(len(tte), dtype=np.float32)
    te_dth_sum = np.zeros(len(tte), dtype=np.float32)
    te_pv_sum = np.zeros(len(tte), dtype=np.float32)
    te_xgbaft_te_sum = np.zeros(len(tte), dtype=np.float32)

    # Precompute test TE via fold-bagging (changes each fold due to training subset)
    for fi, (i_tr, i_va) in enumerate(kf.split(Xtr), start=1):
        print(f"[Tier1.4+PV+TE] Fold {fi}/{args.kfold} | tr={len(i_tr)} va={len(i_va)}")

        # Fold splits (train-space indices)
        X_tr_f, t_tr_f, e_tr_f = Xtr[i_tr], ttr[i_tr], etr[i_tr]
        X_va_f, t_va_f, e_va_f = Xtr[i_va], ttr[i_va], etr[i_va]

        Xg_tr_f = Xgen_tr[i_tr]
        Xg_va_f = Xgen_tr[i_va]

        # Cox(X)
        m1, _, _ = train_cox_one_fold(
            X_tr_f, t_tr_f, e_tr_f,
            X_va_f, t_va_f, e_va_f,
            device=device,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs_base, patience=args.patience_base,
        )
        oof_coxX[i_va] = predict_cox(m1, X_va_f, device)
        te_coxX_sum += predict_cox(m1, Xte, device)

        # Cox(X+zmu)
        Xm_tr = np.concatenate([X_tr_f, z_tr.z_mu[i_tr]], axis=1).astype(np.float32)
        Xm_va = np.concatenate([X_va_f, z_tr.z_mu[i_va]], axis=1).astype(np.float32)
        Xm_te = np.concatenate([Xte, z_te.z_mu], axis=1).astype(np.float32)

        m2, _, _ = train_cox_one_fold(
            Xm_tr, t_tr_f, e_tr_f,
            Xm_va, t_va_f, e_va_f,
            device=device,
            hidden=args.hidden_base, depth=args.depth_base, dropout=args.dropout_base,
            lr=args.lr_base, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs_base, patience=args.patience_base,
        )
        oof_coxXmu[i_va] = predict_cox(m2, Xm_va, device)
        te_coxXmu_sum += predict_cox(m2, Xm_te, device)

        # XGB AFT on Xgen
        xgb_aft, bi_aft = fit_xgb_aft(
            Xg_tr_f, t_tr_f, e_tr_f,
            Xg_va_f, t_va_f, e_va_f,
            device_str=args.device,
            max_depth=args.xgb_max_depth,
            eta=args.xgb_eta,
            rounds=args.xgb_rounds,
            es=args.xgb_es,
            seed=args.seed + 1000 + fi,
        )
        oof_xgbaft[i_va] = predict_xgb_aft_risk(xgb_aft, Xg_va_f, bi_aft)
        te_xgbaft_sum += predict_xgb_aft_risk(xgb_aft, Xgen_te, bi_aft)

        # SAFE DTHazard on Xgen
        mh, _, _, _ = train_dthazard_one_fold(
            Xg_tr_f, t_tr_f, e_tr_f,
            Xg_va_f, t_va_f, e_va_f,
            edges=edges_h,
            device=device,
            emb_dim=args.dt_hazard_emb_dim,
            hidden=args.dt_hazard_hidden,
            depth=args.dt_hazard_depth,
            dropout=args.dropout_base,
            lr=args.lr_base,
            weight_decay=args.weight_decay,
            epochs=args.dt_hazard_epochs,
            patience=args.dt_hazard_patience,
            batch_size=4096,
            seed=args.seed + 777 + fi,
        )
        oof_dthazard[i_va] = dt_integrated_risk(mh, Xg_va_f, n_bins=n_bins_h, device=device)
        te_dth_sum += dt_integrated_risk(mh, Xgen_te, n_bins=n_bins_h, device=device)

        # PseudoValue regressor on Xgen
        mpv, _, _ = train_pv_regressor_one_fold(
            Xg_tr_f, t_tr_f, e_tr_f,
            Xg_va_f, t_va_f, e_va_f,
            tau_months=args.pv_tau_months,
            device=device,
            hidden=args.hidden_base,
            depth=args.depth_base,
            dropout=args.dropout_base,
            lr=args.lr_base,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=args.epochs_base,
            patience=args.patience_base,
            seed=args.seed + 4242 + fi,
        )
        oof_pv[i_va] = predict_pv_risk(mpv, Xg_va_f, device)
        te_pv_sum += predict_pv_risk(mpv, Xgen_te, device)

        # ===== Target Encoding (fold-safe) =====
        df_cat_tr_f = df_cat_tr_all.iloc[i_tr].reset_index(drop=True)
        df_cat_va_f = df_cat_tr_all.iloc[i_va].reset_index(drop=True)

        TE_va = build_target_encodings_fold(
            df_cat_tr=df_cat_tr_f,
            t_tr=t_tr_f,
            e_tr=e_tr_f,
            df_cat_apply=df_cat_va_f,
            tau_months=args.te_tau_months,
            alpha=float(args.te_alpha),
        )
        TE_te = build_target_encodings_fold(
            df_cat_tr=df_cat_tr_f,
            t_tr=t_tr_f,
            e_tr=e_tr_f,
            df_cat_apply=df_cat_te_all,
            tau_months=args.te_tau_months,
            alpha=float(args.te_alpha),
        )

        Xg_te_tr = Xg_tr_f  # train fold Xgen
        Xg_te_va = np.concatenate([Xg_va_f, TE_va], axis=1).astype(np.float32)
        Xg_te_tr2 = np.concatenate([Xg_te_tr, build_target_encodings_fold(
            df_cat_tr=df_cat_tr_f, t_tr=t_tr_f, e_tr=e_tr_f,
            df_cat_apply=df_cat_tr_f, tau_months=args.te_tau_months, alpha=float(args.te_alpha)
        )], axis=1).astype(np.float32)

        Xg_te_te = np.concatenate([Xgen_te, TE_te], axis=1).astype(np.float32)

        # XGB AFT on [Xgen + TE]
        xgb_aft_te, bi_aft_te = fit_xgb_aft(
            Xg_te_tr2, t_tr_f, e_tr_f,
            Xg_te_va, t_va_f, e_va_f,
            device_str=args.device,
            max_depth=max(3, args.xgb_max_depth),  # TE often benefits from a bit more depth; keep safe
            eta=args.xgb_eta,
            rounds=args.xgb_rounds,
            es=args.xgb_es,
            seed=args.seed + 2000 + fi,
        )
        oof_xgbaft_te[i_va] = predict_xgb_aft_risk(xgb_aft_te, Xg_te_va, bi_aft_te)
        te_xgbaft_te_sum += predict_xgb_aft_risk(xgb_aft_te, Xg_te_te, bi_aft_te)

    # Bagged test preds
    te_coxX = te_coxX_sum / float(args.kfold)
    te_coxXmu = te_coxXmu_sum / float(args.kfold)
    te_xgbaft = te_xgbaft_sum / float(args.kfold)
    te_dthazard = te_dth_sum / float(args.kfold)
    te_pv = te_pv_sum / float(args.kfold)
    te_xgbaft_te = te_xgbaft_te_sum / float(args.kfold)

    # Base OOF metrics
    ci_coxX = cindex(ttr, etr, oof_coxX)
    ci_coxXmu = cindex(ttr, etr, oof_coxXmu)
    ci_xgbaft = cindex(ttr, etr, oof_xgbaft)
    ci_dth = cindex(ttr, etr, oof_dthazard)
    ci_pv = cindex(ttr, etr, oof_pv)
    ci_xgbaft_te = cindex(ttr, etr, oof_xgbaft_te)

    print(f"[Tier1.4+PV+TE] OOF base CIs: "
          f"CoxX={ci_coxX:.4f} CoxXmu={ci_coxXmu:.4f} "
          f"XGBaft={ci_xgbaft:.4f} DTHazard={ci_dth:.4f} PVtau={ci_pv:.4f} "
          f"XGBaftTE={ci_xgbaft_te:.4f}")

    # Stack matrices (add XGBaftTE)
    X_stack_oof = np.vstack([oof_coxX, oof_coxXmu, oof_xgbaft, oof_dthazard, oof_pv, oof_xgbaft_te]).T.astype(np.float32)
    te_stack = np.vstack([te_coxX, te_coxXmu, te_xgbaft, te_dthazard, te_pv, te_xgbaft_te]).T.astype(np.float32)

    # Meta
    best_meta = None
    best_meta_ci = None
    best_wd = None
    best_ep = None
    scaler_meta = None

    if args.ablate_no_meta:
        # Keep it simple: mean rank ensemble (scale-robust)
        # (Rank-average is safe, but we already have standardization meta below)
        if args.no_meta_strategy == "bestbase":
            base_cis = np.array([ci_coxX, ci_coxXmu, ci_xgbaft, ci_dth, ci_pv, ci_xgbaft_te], dtype=np.float32)
            k_best = int(base_cis.argmax())
            oof_meta = X_stack_oof[:, k_best].astype(np.float32)
            te_meta = te_stack[:, k_best].astype(np.float32)
            print(f"[Tier1.4+PV+TE] NO-META: bestbase k={k_best}")
        else:
            # meanrank
            def meanrank(preds: np.ndarray) -> np.ndarray:
                n, m = preds.shape
                ranks = np.zeros_like(preds, dtype=np.float32)
                for j in range(m):
                    order = np.argsort(preds[:, j], kind="mergesort")
                    r = np.empty(n, dtype=np.float32)
                    r[order] = np.arange(n, dtype=np.float32)
                    ranks[:, j] = r
                return ranks.mean(axis=1)
            oof_meta = meanrank(X_stack_oof).astype(np.float32)
            te_meta = meanrank(te_stack).astype(np.float32)
            print("[Tier1.4+PV+TE] NO-META: meanrank ensemble")
        ci_oof_meta = cindex(ttr, etr, oof_meta)
    else:
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(ttr))
        n_va = max(300, int(0.2 * len(ttr)))
        meta_va_idx = perm[:n_va]
        meta_tr_idx = perm[n_va:]

        Xm_tr = X_stack_oof[meta_tr_idx]
        Xm_va = X_stack_oof[meta_va_idx]
        tm_tr, em_tr = ttr[meta_tr_idx], etr[meta_tr_idx]
        tm_va, em_va = ttr[meta_va_idx], etr[meta_va_idx]

        # Standardize stack columns (train stats only)
        Xm_tr_z, Xm_va_z, scaler_meta = standardize_train_apply(Xm_tr, Xm_va)

        wd_grid = [float(x) for x in args.wd_meta_grid.split(",")]
        best_meta_ci = -1.0
        for wd in wd_grid:
            meta, ep, ci = train_ranklinear_meta(
                Xm_tr_z, tm_tr, em_tr,
                Xm_va_z, tm_va, em_va,
                device=device,
                lr=args.lr_meta,
                weight_decay=wd,
                epochs=args.epochs_meta,
                patience=args.patience_meta,
                seed=args.seed,
            )
            if ci > best_meta_ci:
                best_meta_ci = ci
                best_meta = meta
                best_ep = ep
                best_wd = wd

        print(f"[Tier1.4+PV+TE] Meta best val CI={best_meta_ci:.4f} ep={best_ep} wd={best_wd}")

        X_stack_oof_z = standardize_apply(X_stack_oof, scaler_meta)
        oof_meta = predict_ranklinear(best_meta, X_stack_oof_z, device)
        ci_oof_meta = cindex(ttr, etr, oof_meta)

        te_stack_z = standardize_apply(te_stack, scaler_meta)
        te_meta = predict_ranklinear(best_meta, te_stack_z, device)

    print(f"[Tier1.4+PV+TE] OOF meta C-index train={ci_oof_meta:.4f}")
    ci_test = cindex(tte, ete, te_meta)
    print(f"[Tier1.4+PV+TE] TEST C-index={ci_test:.4f}")

    # Bootstrap meta vs best base (optional)
    bootstrap_results = None
    if args.bootstrap:
        base_te_cis = [cindex(tte, ete, te_stack[:, k]) for k in range(te_stack.shape[1])]
        k_best = int(np.argmax(base_te_cis))
        pred_best = te_stack[:, k_best]
        bootstrap_results = paired_bootstrap_delta_cindex(
            tte, ete, te_meta, pred_best, B=args.bootstrap_B, seed=args.seed + 999
        )
        bootstrap_results["best_base_k"] = k_best
        bootstrap_results["best_base_ci"] = float(base_te_cis[k_best])
        print(f"[Tier1.4+PV+TE] Bootstrap ΔCI(meta-bestbase)={bootstrap_results['mean_delta']:.5f} "
              f"CI95={bootstrap_results['ci95']} p={bootstrap_results['p_two_sided']:.4g}")

    # Save artifacts
    oof_path = os.path.join(out_dir, f"tier1_4_xgbstack_oof_{args.save_tag}.npz")
    met_path = os.path.join(out_dir, f"tier1_4_xgbstack_metrics_{args.save_tag}.json")

    np.savez(
        oof_path,
        ttr=ttr, etr=etr, tte=tte, ete=ete,
        feat_names=np.array(feat_names, dtype=object),
        ckpt_feature_columns=np.array(ckpt_feature_cols, dtype=object) if ckpt_feature_cols is not None else None,
        mc_samples=args.mc_samples,
        pv_tau_months=int(args.pv_tau_months),
        te_tau_months=int(args.te_tau_months),
        te_alpha=float(args.te_alpha),
        z_mu_tr=z_tr.z_mu, z_sd_tr=z_tr.z_sd,
        z_mu_te=z_te.z_mu, z_sd_te=z_te.z_sd,
        oof_coxX=oof_coxX,
        oof_coxXmu=oof_coxXmu,
        oof_xgbaft=oof_xgbaft,
        oof_dthazard=oof_dthazard,
        oof_pv=oof_pv,
        oof_xgbaft_te=oof_xgbaft_te,
        X_stack_oof=X_stack_oof,
        oof_meta=oof_meta,
        te_stack=te_stack,
        te_meta=te_meta,
        seed=args.seed,
        genai_mode=genai_mode,
        meta_scaler_mu=(scaler_meta[0] if scaler_meta is not None else None),
        meta_scaler_sd=(scaler_meta[1] if scaler_meta is not None else None),
        cat_cols=np.array(cat_cols, dtype=object),
    )
    print(f"[Tier1.4+PV+TE] Saved OOF npz: {oof_path}")

    metrics = {
        "tag": args.save_tag,
        "seed": args.seed,
        "device": args.device,
        "genai_mode": genai_mode,
        "pv_tau_months": int(args.pv_tau_months),
        "te_tau_months": int(args.te_tau_months),
        "te_alpha": float(args.te_alpha),
        "base_oof_cindex": {
            "CoxX": float(ci_coxX),
            "CoxXmu": float(ci_coxXmu),
            "XGBaft": float(ci_xgbaft),
            "DTHazard": float(ci_dth),
            "PVtau": float(ci_pv),
            "XGBaftTE": float(ci_xgbaft_te),
        },
        "oof_meta_cindex": float(ci_oof_meta),
        "test_cindex": float(ci_test),
        "meta_val_best": {
            "val_ci": float(best_meta_ci) if best_meta_ci is not None else None,
            "epoch": int(best_ep) if best_ep is not None else None,
            "weight_decay": float(best_wd) if best_wd is not None else None,
        },
        "bootstrap": bootstrap_results,
        "args": vars(args),
        "xgb_version": xgb.__version__,
        "notes": {
            "stack_includes": ["CoxX", "CoxXmu", "XGBaft", "DTHazard", "PVtau", "XGBaftTE"],
            "target_encoding": {
                "features_per_cat": ["smoothed_event_rate", "smoothed_KM_S(tau)", "log1p_count"],
                "fold_safe": True,
                "train_only_stats": True,
            },
            "test_predictions": "cross-fold bagging (average of fold models)",
            "meta_standardization": True,
        }
    }
    with open(met_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Tier1.4+PV+TE] Saved metrics: {met_path}")


if __name__ == "__main__":
    main()
