#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_ablations_multiseed_nodt.py  (DT-FREE)

Why this exists:
- The existing Scripts/tier1_4_Gen/run_tier1_4_multiseed.py cannot pass arbitrary
  arguments (e.g. --pv_tau_months, --k_pheno, --te_alpha) to the downstream script.
- This runner calls each ablation script directly for each seed, then reads the
  produced metrics JSON and aggregates.

DT policy:
- This runner does NOT run any DT models and does NOT include DT in any ablation.

Outputs:
- Output/Paper/Ablations/ablation_plan.json
- Output/Paper/Ablations/ablation_results_long.csv
- Output/Paper/Ablations/ablation_summary_meanstd.csv
- Output/Paper/Ablations/ablation_summary_median_iqr.csv
- Output/Paper/RunLogs/ablations_commands.txt
"""

import os
import sys
import json
import argparse
import subprocess
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd


# ---------------------------
# Utilities
# ---------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def mean_std(vals: List[float]):
    x = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x.mean()), 0.0
    return float(x.mean()), float(x.std(ddof=1))


def median_iqr(vals: List[float]):
    x = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    q1 = float(np.quantile(x, 0.25))
    med = float(np.quantile(x, 0.50))
    q3 = float(np.quantile(x, 0.75))
    return med, q1, q3


def fmt_median_iqr(med, q1, q3, nd=4):
    if np.isnan(med):
        return ""
    return f"{med:.{nd}f} [{q1:.{nd}f}, {q3:.{nd}f}]"


def load_metrics_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


@dataclass
class Ablation:
    name: str
    base_tag: str
    script: str
    extra_args: List[str]


# ---------------------------
# DT-FREE ablation suite
# ---------------------------
def default_ablations(project_root: str) -> List[Ablation]:
    """
    DT-FREE ablation set.
    Edit paths if your filenames differ.
    """
    # Canonical script includes DT baseline internally (DTavg), which you DO NOT want.
    # So do NOT use the canonical script unless you have a DT-free variant.
    # Instead, use your DT-free "PVFIX_*" or "PHENOTYPE_SAFE" scripts that you control.

    pvfix = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai_xgbstack_PSEUDOVAL_SAFE_FIXED.py")
    pv_te = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_tier1_4_PVFIX_TARGETENC_SAFE.py")
    pheno = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_tier1_4_PVFIX_PHENOTYPE_SAFE.py")

    abls = [
        Ablation(
            name="PV-FIX baseline (no DT)",
            base_tag="ABL_PVFIX_BASE",
            script=pvfix,
            extra_args=["--pv_tau_months", "60"],
        ),
        Ablation(
            name="PV-FIX + TargetEnc (no DT)",
            base_tag="ABL_PVFIX_TE",
            script=pv_te,
            extra_args=["--pv_tau_months", "60", "--te_tau_months", "60", "--te_alpha", "50"],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist K=16 (no DT)",
            base_tag="ABL_PVFIX_PHENODIST_K16",
            script=pheno,
            extra_args=["--pv_tau_months", "60", "--k_pheno", "16", "--kmeans_n_init", "20"],
        ),
        Ablation(
            name="PhenotypeDist K=16 NO-META (meanrank) (no DT)",
            base_tag="ABL_PHENODIST_K16_NOMETA",
            script=pheno,
            extra_args=["--pv_tau_months", "60", "--k_pheno", "16", "--kmeans_n_init", "20",
                        "--ablate_no_meta", "--no_meta_strategy", "meanrank"],
        ),
        Ablation(
            name="PhenotypeDist K=16 NO-GENAI (no DT)",
            base_tag="ABL_PHENODIST_K16_NOGENAI",
            script=pheno,
            extra_args=["--pv_tau_months", "60", "--k_pheno", "16", "--kmeans_n_init", "20",
                        "--ablate_no_genai"],
        ),
        Ablation(
            name="PhenotypeDist K=16 NO-MC (no DT)",
            base_tag="ABL_PHENODIST_K16_NOMC",
            script=pheno,
            extra_args=["--pv_tau_months", "60", "--k_pheno", "16", "--kmeans_n_init", "20",
                        "--ablate_no_mc"],
        ),
        Ablation(
            name="PhenotypeDist K=16 NO-ZSD (no DT)",
            base_tag="ABL_PHENODIST_K16_NOZSD",
            script=pheno,
            extra_args=["--pv_tau_months", "60", "--k_pheno", "16", "--kmeans_n_init", "20",
                        "--ablate_no_zsd"],
        ),
    ]

    return abls


# ---------------------------
# Main
# ---------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--nd", type=int, default=4)
    return ap.parse_args()


def main():
    args = parse_args()
    project_root = args.project_root
    out_dir = os.path.join(project_root, "Output")

    paper_dir = os.path.join(out_dir, "Paper")
    abl_dir = os.path.join(paper_dir, "Ablations")
    log_dir = os.path.join(paper_dir, "RunLogs")
    ensure_dir(out_dir)
    ensure_dir(abl_dir)
    ensure_dir(log_dir)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip() != ""]
    ablations = default_ablations(project_root)

    plan_json = os.path.join(abl_dir, "ablation_plan.json")
    with open(plan_json, "w") as f:
        json.dump([asdict(a) for a in ablations], f, indent=2)

    cmd_log_path = os.path.join(log_dir, "ablations_commands.txt")
    cmd_log = open(cmd_log_path, "w", encoding="utf-8")

    rows = []

    for abl in ablations:
        print(f"\n[ABL] === {abl.base_tag}: {abl.name} ===")
        for s in seeds:
            tag = f"{abl.base_tag}_seed{s}"

            cmd = [
                sys.executable, abl.script,
                "--device", args.device,
                "--project_root", project_root,
                "--ckpt", args.ckpt,
                "--kfold", str(args.kfold),
                "--mc_samples", str(args.mc_samples),
                "--seed", str(s),
                "--save_tag", tag,
            ] + abl.extra_args

            print("[ABL] Running:", " ".join(cmd))
            cmd_log.write(" ".join(cmd) + "\n")
            cmd_log.flush()

            subprocess.run(cmd, check=True)

            met_path = os.path.join(out_dir, f"tier1_4_xgbstack_metrics_{tag}.json")
            if not os.path.exists(met_path):
                raise RuntimeError(f"Missing metrics JSON: {met_path}")

            m = load_metrics_json(met_path)
            rows.append({
                "ablation_tag": abl.base_tag,
                "ablation_name": abl.name,
                "seed": s,
                "run_tag": tag,
                "test_cindex": m.get("test_cindex"),
                "oof_meta_cindex": m.get("oof_meta_cindex"),
                "genai_mode": m.get("genai_mode"),
                "metrics_path": met_path,
            })

    cmd_log.close()

    df_long = pd.DataFrame(rows).sort_values(["ablation_tag", "seed"])
    long_csv = os.path.join(abl_dir, "ablation_results_long.csv")
    df_long.to_csv(long_csv, index=False)

    # Aggregates
    agg_rows = []
    for tag, g in df_long.groupby("ablation_tag"):
        name = g["ablation_name"].iloc[0]
        test_vals = pd.to_numeric(g["test_cindex"], errors="coerce").tolist()
        oof_vals = pd.to_numeric(g["oof_meta_cindex"], errors="coerce").tolist()

        test_mean, test_std = mean_std(test_vals)
        oof_mean, oof_std = mean_std(oof_vals)

        test_med, test_q1, test_q3 = median_iqr(test_vals)
        oof_med, oof_q1, oof_q3 = median_iqr(oof_vals)

        agg_rows.append({
            "ablation_tag": tag,
            "ablation_name": name,
            "n_seeds": int(g["seed"].nunique()),
            "test_cindex_mean": test_mean,
            "test_cindex_std": test_std,
            "oof_meta_cindex_mean": oof_mean,
            "oof_meta_cindex_std": oof_std,
            "test_cindex_median_iqr": fmt_median_iqr(test_med, test_q1, test_q3, nd=args.nd),
            "oof_meta_cindex_median_iqr": fmt_median_iqr(oof_med, oof_q1, oof_q3, nd=args.nd),
        })

    df_agg = pd.DataFrame(agg_rows).sort_values("test_cindex_mean", ascending=False)

    meanstd_csv = os.path.join(abl_dir, "ablation_summary_meanstd.csv")
    df_agg.to_csv(meanstd_csv, index=False)

    median_csv = os.path.join(abl_dir, "ablation_summary_median_iqr.csv")
    df_agg[[
        "ablation_tag", "ablation_name", "n_seeds",
        "test_cindex_median_iqr", "oof_meta_cindex_median_iqr"
    ]].to_csv(median_csv, index=False)

    print("\n[OK] DT-FREE Ablation outputs written:")
    print(" -", plan_json)
    print(" -", cmd_log_path)
    print(" -", long_csv)
    print(" -", meanstd_csv)
    print(" -", median_csv)


if __name__ == "__main__":
    main()
