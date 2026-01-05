#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, subprocess, sys
import numpy as np
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--ckpt", type=str, required=True)

    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--base_tag", type=str, required=True)

    ap.add_argument("--script", type=str,
                    default="Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai_xgbstack.py",
                    help="Path to Tier1.4 script (frozen recommended).")

    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--k_bins", type=int, default=30)
    ap.add_argument("--mc_samples", type=int, default=20)

    # Ablations
    ap.add_argument("--ablate_no_genai", action="store_true")
    ap.add_argument("--ablate_no_mc", action="store_true")
    ap.add_argument("--ablate_no_zsd", action="store_true")
    ap.add_argument("--ablate_no_meta", action="store_true")
    ap.add_argument("--no_meta_strategy", type=str, default="meanrank", choices=["meanrank", "bestbase"])

    # Optional within-run bootstrap (meta vs best base)
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--bootstrap_B", type=int, default=2000)

    return ap.parse_args()

def mean_std(vals):
    x = np.array([v for v in vals if v is not None], dtype=np.float64)
    if len(x) == 0:
        return None, None
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0

def main():
    args = parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip() != ""]
    out_dir = os.path.join(args.project_root, "Output")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    run_refs = []

    for s in seeds:
        tag = f"{args.base_tag}_seed{s}"
        cmd = [
            sys.executable, args.script,
            "--device", args.device,
            "--project_root", args.project_root,
            "--ckpt", args.ckpt,
            "--kfold", str(args.kfold),
            "--k_bins", str(args.k_bins),
            "--mc_samples", str(args.mc_samples),
            "--seed", str(s),
            "--save_tag", tag,
        ]

        if args.ablate_no_genai: cmd.append("--ablate_no_genai")
        if args.ablate_no_mc: cmd.append("--ablate_no_mc")
        if args.ablate_no_zsd: cmd.append("--ablate_no_zsd")
        if args.ablate_no_meta:
            cmd.append("--ablate_no_meta")
            cmd += ["--no_meta_strategy", args.no_meta_strategy]

        if args.bootstrap:
            cmd.append("--bootstrap")
            cmd += ["--bootstrap_B", str(args.bootstrap_B)]

        print("\n[driver] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        met_path = os.path.join(out_dir, f"tier1_4_xgbstack_metrics_{tag}.json")
        oof_path = os.path.join(out_dir, f"tier1_4_xgbstack_oof_{tag}.npz")
        if not os.path.exists(met_path):
            raise RuntimeError(f"Missing metrics file: {met_path}")

        with open(met_path, "r") as f:
            m = json.load(f)

        boot = m.get("bootstrap", None) or {}
        modes = m.get("modes", None) or {}

        rows.append({
            "seed": s,
            "tag": m.get("tag"),
            "test_cindex": m.get("test_cindex"),
            "oof_meta_cindex": m.get("oof_meta_cindex"),
            "genai_mode": modes.get("genai_mode"),
            "ablate_no_genai": modes.get("ablate_no_genai"),
            "ablate_no_mc": modes.get("ablate_no_mc"),
            "ablate_no_zsd": modes.get("ablate_no_zsd"),
            "ablate_no_meta": modes.get("ablate_no_meta"),
            "no_meta_strategy": modes.get("no_meta_strategy"),
            "bootstrap_mean_delta": boot.get("mean_delta"),
            "bootstrap_ci95_lo": (boot.get("ci95", [None, None])[0] if "ci95" in boot else None),
            "bootstrap_ci95_hi": (boot.get("ci95", [None, None])[1] if "ci95" in boot else None),
            "bootstrap_p": boot.get("p_two_sided"),
            "metrics_path": met_path,
            "oof_path": oof_path if os.path.exists(oof_path) else None,
        })

        run_refs.append({"seed": s, "tag": tag, "metrics": met_path, "oof": oof_path})

    df = pd.DataFrame(rows).sort_values("seed")
    csv_path = os.path.join(out_dir, f"summary_multiseed_{args.base_tag}.csv")
    df.to_csv(csv_path, index=False)

    test_mean, test_std = mean_std(df["test_cindex"].tolist())
    oof_mean, oof_std = mean_std(df["oof_meta_cindex"].tolist())

    summary = {
        "base_tag": args.base_tag,
        "seeds": seeds,
        "n_runs": len(seeds),
        "modes": {
            "ablate_no_genai": bool(args.ablate_no_genai),
            "ablate_no_mc": bool(args.ablate_no_mc),
            "ablate_no_zsd": bool(args.ablate_no_zsd),
            "ablate_no_meta": bool(args.ablate_no_meta),
            "no_meta_strategy": args.no_meta_strategy if args.ablate_no_meta else None,
        },
        "aggregate": {
            "test_cindex_mean": test_mean,
            "test_cindex_std": test_std,
            "oof_meta_cindex_mean": oof_mean,
            "oof_meta_cindex_std": oof_std,
        },
        "runs": run_refs,
        "csv": csv_path,
    }

    json_path = os.path.join(out_dir, f"summary_multiseed_{args.base_tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[driver] Wrote:")
    print(" -", csv_path)
    print(" -", json_path)
    print("\n[driver] Aggregate:")
    print(" test C-index mean±std =", test_mean, "±", test_std)
    print("  oof C-index mean±std =", oof_mean, "±", oof_std)

if __name__ == "__main__":
    main()
