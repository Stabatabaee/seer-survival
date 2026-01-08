#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_calibration_utility_plots.py

Creates:
  1) Calibration plot at a fixed horizon t0 (months)
  2) Calibration table (per-bin observed vs predicted)
  3) Clinical utility plot (Decision Curve Analysis / Net Benefit)

Works with your Tier1.4 saved .npz schema:
  - test time/event: tte, ete   (also supports other aliases)
  - test prediction: te_meta (preferred) or te_stack (fallback)

Notes:
  - te_meta is typically a *risk score* (higher = worse) and not a probability.
  - We map the score -> probability of event by t0 using IPCW-weighted Platt scaling
    (logistic regression) fit on the *test set* for plotting purposes.
    If you prefer: fit calibrator on OOF and apply to test, tell me and I’ll adjust.
  - Observed event probability in bins is computed with IPCW for censoring before t0.

Outputs under: {out_dir}/{run_tag}/
  - calibration_t{t0}_bins{n_bins}.png
  - dca_t{t0}.png
  - calibration_table_t{t0}_bins{n_bins}.csv
  - summary_t{t0}.json
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression


# -------------------------
# Helpers
# -------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def pick_first_key(d, keys, what: str):
    for k in keys:
        if k in d:
            return d[k]
    raise KeyError(
        f"Could not find {what}. Tried keys={keys}. Available keys={sorted(list(d.keys()))}"
    )


def sigmoid(x):
    x = np.asarray(x)
    # stable sigmoid
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out


# -------------------------
# IPCW for binary event by t0
# -------------------------
def km_censor_survival(times, is_censored_event):
    """
    Kaplan–Meier survival curve for the *censoring* distribution.

    times: array of follow-up times
    is_censored_event: 1 if censoring occurred at that time, else 0
    Returns: unique_times, S_c(t) values at those times (right-continuous steps)
    """
    times = np.asarray(times, dtype=float)
    d = np.asarray(is_censored_event, dtype=int)

    uniq = np.unique(times)
    S = 1.0
    S_at = []

    for t in uniq:
        at_risk = np.sum(times >= t)
        if at_risk <= 0:
            S_at.append(S)
            continue
        d_t = np.sum((times == t) & (d == 1))
        # KM step
        S *= (1.0 - d_t / at_risk)
        S_at.append(S)

    return uniq, np.asarray(S_at, dtype=float)


def step_surv_eval(uniq_t, S_at, x):
    """
    Evaluate right-continuous step survival S(x) using KM steps.
    Returns S at each x.
    """
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x, dtype=float)
    # for each x, find last uniq_t <= x
    idx = np.searchsorted(uniq_t, x, side="right") - 1
    m = idx >= 0
    out[m] = S_at[idx[m]]
    return out


def ipcw_weights_for_t0(t, e, t0):
    """
    IPCW weights for binary endpoint Y=I(T<=t0, event=1).

    If an individual is censored before t0, they are not usable for Y and weight=0.
    Otherwise weight = 1 / G(min(T, t0)), where G is censoring survival.

    Returns:
      y (0/1), w (>=0), usable_mask
    """
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=int)

    # Define censoring indicator: censoring happens when e==0
    cens_event = (e == 0).astype(int)

    uniq, G_at = km_censor_survival(t, cens_event)
    # G(u) for u = min(t, t0)
    u = np.minimum(t, float(t0))
    G_u = step_surv_eval(uniq, G_at, u)
    G_u = np.clip(G_u, 1e-8, 1.0)

    # Usable: not censored before t0
    usable = ~((e == 0) & (t < t0))

    # Binary outcome
    y = ((e == 1) & (t <= t0)).astype(int)

    w = np.zeros_like(t, dtype=float)
    w[usable] = 1.0 / G_u[usable]
    return y, w, usable


# -------------------------
# Calibration binning
# -------------------------
def calibration_bins(p, y, w, n_bins):
    """
    Compute weighted calibration by bins on predicted probability p.

    Returns a dict with per-bin:
      - p_mean
      - y_mean (IPCW-weighted)
      - n (count)
      - w_sum
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=float)

    # bin edges on p quantiles (robust)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(p, qs)
    # ensure strictly increasing edges (handle ties)
    edges[0] = 0.0
    edges[-1] = 1.0
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = min(1.0, edges[i - 1] + 1e-6)

    bin_id = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        m = bin_id == b
        if not np.any(m):
            rows.append(
                dict(bin=b, p_mean=np.nan, y_mean=np.nan, n=0, w_sum=0.0, p_min=np.nan, p_max=np.nan)
            )
            continue
        w_b = w[m]
        y_b = y[m]
        p_b = p[m]
        w_sum = float(np.sum(w_b))
        p_mean = float(np.average(p_b, weights=np.maximum(w_b, 1e-12)))
        y_mean = float(np.sum(w_b * y_b) / max(w_sum, 1e-12))
        rows.append(
            dict(
                bin=b,
                p_mean=p_mean,
                y_mean=y_mean,
                n=int(np.sum(m)),
                w_sum=w_sum,
                p_min=float(np.min(p_b)),
                p_max=float(np.max(p_b)),
            )
        )

    return {
        "edges": edges.tolist(),
        "rows": rows,
    }


# -------------------------
# Decision Curve Analysis
# -------------------------
def decision_curve(p, y, w, thresholds):
    """
    Weighted decision curve (net benefit) for binary outcome y at t0.
    Uses IPCW weights w (0 for unusable).
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=float)

    # prevalence (weighted)
    prev = float(np.sum(w * y) / max(np.sum(w), 1e-12))

    nb_model = []
    nb_all = []
    nb_none = []

    for pt in thresholds:
        pt = float(pt)
        treat = p >= pt

        TP = float(np.sum(w[treat] * y[treat]))
        FP = float(np.sum(w[treat] * (1 - y[treat])))
        Nw = float(np.sum(w))

        # Net benefit
        nb = (TP / max(Nw, 1e-12)) - (FP / max(Nw, 1e-12)) * (pt / max(1 - pt, 1e-12))
        nb_model.append(nb)

        # Treat all
        nb_a = prev - (1 - prev) * (pt / max(1 - pt, 1e-12))
        nb_all.append(nb_a)

        # Treat none
        nb_none.append(0.0)

    return np.array(nb_model), np.array(nb_all), np.array(nb_none), prev


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", required=True)
    ap.add_argument("--run_tag", required=True, help="e.g., ABL_PVFIX_PHENODIST_K16_seed0")
    ap.add_argument("--t0_months", type=float, required=True)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--thresholds", type=str, default="0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5")
    args = ap.parse_args()

    project_root = args.project_root
    run_tag = args.run_tag
    t0 = float(args.t0_months)
    n_bins = int(args.n_bins)

    npz_path = os.path.join(project_root, "Output", f"tier1_4_xgbstack_oof_{run_tag}.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing: {npz_path}")

    out_dir = os.path.join(project_root, args.out_dir, run_tag)
    ensure_dir(out_dir)

    npz = np.load(npz_path, allow_pickle=True)

    # --- Load test time/event with robust aliases ---
    t_test = pick_first_key(npz, ["tte", "time_test", "t_te", "t_test", "T_test"], "test time")
    e_test = pick_first_key(npz, ["ete", "event_test", "e_te", "e_test", "E_test"], "test event")
    t_test = np.asarray(t_test, dtype=float).reshape(-1)
    e_test = np.asarray(e_test, dtype=int).reshape(-1)

    # --- Load predictions: prefer te_meta ---
    if "te_meta" in npz:
        score = np.asarray(npz["te_meta"]).reshape(-1)
        score_name = "te_meta"
    elif "te_stack" in npz:
        te_stack = np.asarray(npz["te_stack"])
        score = te_stack[:, -1].reshape(-1) if te_stack.ndim == 2 else te_stack.reshape(-1)
        score_name = "te_stack_lastcol"
    else:
        raise KeyError(
            f"Could not find test predictions. Need te_meta or te_stack. Keys={sorted(list(npz.keys()))}"
        )

    if score.shape[0] != t_test.shape[0]:
        raise ValueError(f"Prediction length {score.shape[0]} != test size {t_test.shape[0]}")

    # --- IPCW y,w for event-by-t0 ---
    y, w, usable = ipcw_weights_for_t0(t_test, e_test, t0)
    # Keep only usable rows for calibration fit/eval
    y_u = y[usable]
    w_u = w[usable]
    s_u = score[usable]

    # --- Calibrate score -> probability via weighted Platt scaling ---
    # We fit on test for plotting. If you want OOF-fit calibrator, we can switch.
    X = s_u.reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=200)
    lr.fit(X, y_u, sample_weight=w_u)
    p_u = lr.predict_proba(X)[:, 1]

    # --- Calibration bins ---
    cal = calibration_bins(p_u, y_u, w_u, n_bins=n_bins)

    # Summary metrics: IPCW-Brier at t0
    brier = float(np.sum(w_u * (y_u - p_u) ** 2) / max(np.sum(w_u), 1e-12))

    # --- Save calibration table ---
    cal_table_path = os.path.join(out_dir, f"calibration_table_t{int(t0)}_bins{n_bins}.csv")
    with open(cal_table_path, "w") as f:
        f.write("bin,p_min,p_max,p_mean,obs_mean_ipcw,n,w_sum\n")
        for r in cal["rows"]:
            f.write(
                f'{r["bin"]},{r["p_min"]},{r["p_max"]},{r["p_mean"]},{r["y_mean"]},{r["n"]},{r["w_sum"]}\n'
            )

    # --- Plot calibration ---
    fig = plt.figure()
    ax = plt.gca()
    ax.plot([0, 1], [0, 1], linestyle="--")
    p_means = [r["p_mean"] for r in cal["rows"] if np.isfinite(r["p_mean"])]
    y_means = [r["y_mean"] for r in cal["rows"] if np.isfinite(r["p_mean"])]
    ax.plot(p_means, y_means, marker="o")
    ax.set_xlabel(f"Predicted P(event by {int(t0)} months) (calibrated)")
    ax.set_ylabel(f"Observed P(event by {int(t0)} months) (IPCW)")
    ax.set_title(f"Calibration @ {int(t0)} months | score={score_name} | Brier={brier:.4f}")
    cal_plot_path = os.path.join(out_dir, f"calibration_t{int(t0)}_bins{n_bins}.png")
    fig.tight_layout()
    fig.savefig(cal_plot_path, dpi=200)
    plt.close(fig)

    # --- Decision curve ---
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    thresholds = np.array(sorted(set(thresholds)))
    nb_model, nb_all, nb_none, prev = decision_curve(p_u, y_u, w_u, thresholds)

    fig = plt.figure()
    ax = plt.gca()
    ax.plot(thresholds, nb_model, label="Model")
    ax.plot(thresholds, nb_all, linestyle="--", label="Treat all")
    ax.plot(thresholds, nb_none, linestyle="--", label="Treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(f"DCA @ {int(t0)} months | prevalence(IPCW)={prev:.3f}")
    ax.legend()
    dca_plot_path = os.path.join(out_dir, f"dca_t{int(t0)}.png")
    fig.tight_layout()
    fig.savefig(dca_plot_path, dpi=200)
    plt.close(fig)

    # --- Save summary JSON ---
    summary = {
        "run_tag": run_tag,
        "npz_path": npz_path,
        "t0_months": t0,
        "n_bins": n_bins,
        "score_used": score_name,
        "n_test": int(len(t_test)),
        "n_usable_ipcw": int(np.sum(usable)),
        "brier_ipcw": brier,
        "prevalence_ipcw": prev,
        "outputs": {
            "calibration_plot": cal_plot_path,
            "dca_plot": dca_plot_path,
            "calibration_table": cal_table_path,
        },
    }
    summary_path = os.path.join(out_dir, f"summary_t{int(t0)}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("[OK] Wrote:")
    print(" -", cal_plot_path)
    print(" -", dca_plot_path)
    print(" -", cal_table_path)
    print(" -", summary_path)


if __name__ == "__main__":
    main()
