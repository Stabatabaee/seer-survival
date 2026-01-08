#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse
import numpy as np

def cindex(t: np.ndarray, e: np.ndarray, r: np.ndarray) -> float:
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

def paired_bootstrap_delta(t, e, pred_A, pred_B, B=5000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(t)
    deltas = np.zeros(B, dtype=np.float64)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        deltas[b] = cindex(t[idx], e[idx], pred_A[idx]) - cindex(t[idx], e[idx], pred_B[idx])
    mean_delta = float(deltas.mean())
    lo = float(np.quantile(deltas, 0.025))
    hi = float(np.quantile(deltas, 0.975))
    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return mean_delta, (lo, hi), p_two

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_A", type=str, required=True,
                    help="Output/summary_multiseed_<tagA>.json")
    ap.add_argument("--summary_B", type=str, required=True,
                    help="Output/summary_multiseed_<tagB>.json")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", type=str, default=None)
    return ap.parse_args()

def load_runs(summary_path):
    with open(summary_path, "r") as f:
        s = json.load(f)
    runs = s["runs"]
    mp = {}
    for r in runs:
        mp[int(r["seed"])] = r["oof"]
    return s, mp

def main():
    args = parse_args()
    sumA, mapA = load_runs(args.summary_A)
    sumB, mapB = load_runs(args.summary_B)

    common_seeds = sorted(set(mapA.keys()) & set(mapB.keys()))
    if len(common_seeds) == 0:
        raise RuntimeError("No common seeds between A and B summaries.")

    per_seed = []
    for s in common_seeds:
        pathA = mapA[s]
        pathB = mapB[s]
        if not (os.path.exists(pathA) and os.path.exists(pathB)):
            raise RuntimeError(f"Missing npz for seed={s}: A={pathA} B={pathB}")

        A = np.load(pathA, allow_pickle=True)
        B = np.load(pathB, allow_pickle=True)

        t = A["tte"].astype(np.float32)
        e = A["ete"].astype(np.float32)
        predA = A["te_meta"].astype(np.float32)
        predB = B["te_meta"].astype(np.float32)

        ciA = cindex(t, e, predA)
        ciB = cindex(t, e, predB)
        delta = ciA - ciB

        mean_d, ci95, p = paired_bootstrap_delta(t, e, predA, predB, B=args.B, seed=args.seed + 1000 + s)

        per_seed.append({
            "seed": s,
            "ci_A": float(ciA),
            "ci_B": float(ciB),
            "delta": float(delta),
            "bootstrap": {
                "B": int(args.B),
                "mean_delta": float(mean_d),
                "ci95": [float(ci95[0]), float(ci95[1])],
                "p_two_sided": float(p),
            }
        })

    deltas = np.array([x["delta"] for x in per_seed], dtype=np.float64)
    overall = {
        "A": {"base_tag": sumA.get("base_tag"), "modes": sumA.get("modes")},
        "B": {"base_tag": sumB.get("base_tag"), "modes": sumB.get("modes")},
        "common_seeds": common_seeds,
        "seed_level": per_seed,
        "seed_aggregate": {
            "delta_mean": float(deltas.mean()),
            "delta_std": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
        }
    }

    if args.out_json is None:
        out_json = os.path.join("Output", f"paired_bootstrap_{sumA.get('base_tag')}_vs_{sumB.get('base_tag')}.json")
    else:
        out_json = args.out_json
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(overall, f, indent=2)

    print("\n[paired] Seeds:", common_seeds)
    print("[paired] Mean Δ (A-B) over seeds:", overall["seed_aggregate"]["delta_mean"],
          "±", overall["seed_aggregate"]["delta_std"])
    print("[paired] Wrote:", out_json)

if __name__ == "__main__":
    main()
