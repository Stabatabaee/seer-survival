import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression


def km_ipcw_weights(time, event, t0):
    """
    Simple IPCW using Kaplan–Meier for censoring.
    """
    order = np.argsort(time)
    time = time[order]
    event = event[order]

    n = len(time)
    at_risk = n
    surv = 1.0
    G = np.ones(n)

    for i in range(n):
        if time[i] <= t0:
            if event[i] == 0:
                surv *= (at_risk - 1) / at_risk
            G[i] = surv
            at_risk -= 1
        else:
            G[i] = surv

    return 1.0 / np.clip(G, 1e-6, None)


def pooled_calibration(pred, time, event, t0, n_bins=8, min_bin=50):
    """
    Pool-all-seeds calibration with adaptive binning.
    """
    # IPCW
    w = km_ipcw_weights(time, event, t0)

    y = ((time <= t0) & (event == 1)).astype(float)

    # Sort by predicted risk
    order = np.argsort(pred)
    pred = pred[order]
    y = y[order]
    w = w[order]

    bins = []
    start = 0
    while start < len(pred):
        end = start
        while end < len(pred) and (end - start) < min_bin:
            end += 1
        bins.append((start, min(end, len(pred))))
        start = end

    p_mean, o_mean, counts = [], [], []

    for s, e in bins:
        if e - s < min_bin:
            continue
        p_mean.append(pred[s:e].mean())
        o_mean.append(np.sum(w[s:e] * y[s:e]) / np.sum(w[s:e]))
        counts.append(e - s)

    return np.array(p_mean), np.array(o_mean), np.array(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", required=True)
    ap.add_argument("--base_tag", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--t0_months", type=float, default=60)
    ap.add_argument("--score_key", default="te_meta")
    ap.add_argument("--out_dir", default="PaperArtifacts")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]

    all_pred, all_time, all_event = [], [], []

    for seed in seeds:
        tag = f"{args.base_tag}_seed{seed}"
        npz = os.path.join(
            args.project_root,
            "Output",
            f"tier1_4_xgbstack_oof_{tag}.npz"
        )
        D = np.load(npz)

        pred = D[args.score_key]
        time = D["tte"]
        event = D["ete"]

        all_pred.append(pred)
        all_time.append(time)
        all_event.append(event)

    all_pred = np.concatenate(all_pred)
    all_time = np.concatenate(all_time)
    all_event = np.concatenate(all_event)

    p, o, c = pooled_calibration(
        all_pred, all_time, all_event, args.t0_months
    )

    os.makedirs(args.out_dir, exist_ok=True)

    # Plot
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", lw=2)
    plt.plot(p, o, "o-", lw=2)
    for i, n in enumerate(c):
        plt.text(p[i], o[i], f"{n}", fontsize=9)

    plt.xlabel(f"Predicted P(event by {args.t0_months} months)")
    plt.ylabel(f"Observed P(event by {args.t0_months} months) (IPCW)")
    plt.title(f"Pooled multi-seed calibration @ {args.t0_months} months")
    plt.grid(True)

    out = os.path.join(
        args.out_dir,
        f"calibration_pooled_{args.base_tag}_t{int(args.t0_months)}.png"
    )
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved pooled calibration to {out}")


if __name__ == "__main__":
    main()
