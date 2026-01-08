#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_ablations_multiseed.py

Paper-grade ablation runner for seer-survival Tier1.4 family.

What it does:
- Runs a list of ablation configurations (each is: script + args)
- For each ablation: calls Scripts/tier1_4_Gen/run_tier1_4_multiseed.py
- Collects per-seed + aggregate metrics into Paper-ready CSVs

Outputs:
- Output/summary_multiseed_<BASE_TAG>.csv/json (from existing runner)
- Output/Paper/Ablations/ablation_results_long.csv
- Output/Paper/Ablations/ablation_summary_meanstd.csv
- Output/Paper/Ablations/ablation_summary_median_iqr.csv
- Output/Paper/RunLogs/ablations_commands.txt

Usage:
python Scripts/paper/run_ablations_multiseed.py \
  --project_root . \
  --device cuda \
  --ckpt Output/cvae_surv_weibull_pretrain.pth \
  --seeds 0,1,2,3,4
"""

import os
import sys
import json
import argparse
import subprocess
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

import numpy as np
import pandas as pd


# ---------------------------
# Utilities
# ---------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def mean_std(x: List[float]):
    x = np.array([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x.mean()), 0.0
    return float(x.mean()), float(x.std(ddof=1))


def median_iqr(x: List[float]):
    x = np.array([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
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


@dataclass
class Ablation:
    """One ablation config = one multi-seed run."""
    name: str
    base_tag: str
    script: str
    extra_args: List[str]


# ---------------------------
# Define your ablation suite
# ---------------------------
def default_ablations(project_root: str) -> List[Ablation]:
    """
    IMPORTANT:
    - Edit this list to match the scripts you actually want in the paper.
    - You can keep all scripts SAFE/leakage-free.
    """

    # Canonical Tier1.4 (your stable reference implementation)
    canonical = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai_xgbstack.py")

    # Your best phenotype model (dist, K=16) – SAFE
    pheno = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_tier1_4_PVFIX_PHENOTYPE_SAFE.py")

    # Your PV-FIX baseline – SAFE (if you have a file name like this)
    pvfix = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai_xgbstack_PSEUDOVAL_SAFE_FIXED.py")

    # Your PV+TargetEnc model – SAFE (if you have this file name)
    pv_te = os.path.join(project_root, "Scripts/tier1_4_Gen/surv_tier1_4_PVFIX_TARGETENC_SAFE.py")

    # ---- Ablation list ----
    # You can add/remove rows. Each row produces one "summary_multiseed_<base_tag>.csv/json".
    abls = [
        Ablation(
            name="Canonical Tier1.4 (GenAI + XGB stack)",
            base_tag="ABL_CANONICAL_TIER1_4",
            script=canonical,
            extra_args=[
                # Canonical has no PV/TE/PHENO. Keep mc=20 in runner.
            ],
        ),
        Ablation(
            name="PV-FIX only",
            base_tag="ABL_PVFIX",
            script=pvfix,
            extra_args=[
                "--pv_tau_months", "60",
            ],
        ),
        Ablation(
            name="PV-FIX + TargetEnc",
            base_tag="ABL_PVFIX_TE",
            script=pv_te,
            extra_args=[
                "--pv_tau_months", "60",
                "--te_tau_months", "60",
                "--te_alpha", "50",
            ],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist (K=16)",
            base_tag="ABL_PVFIX_PHENODIST_K16",
            script=pheno,
            extra_args=[
                "--pv_tau_months", "60",
                "--k_pheno", "16",
                # optional: more stable kmeans
                "--kmeans_n_init", "20",
            ],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist (K=16) NO-META (meanrank)",
            base_tag="ABL_PVFIX_PHENODIST_K16_NOMETA",
            script=pheno,
            extra_args=[
                "--pv_tau_months", "60",
                "--k_pheno", "16",
                "--kmeans_n_init", "20",
                "--ablate_no_meta",
                "--no_meta_strategy", "meanrank",
            ],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist (K=16) NO-GENAI",
            base_tag="ABL_PVFIX_PHENODIST_K16_NOGENAI",
            script=pheno,
            extra_args=[
                "--pv_tau_months", "60",
                "--k_pheno", "16",
                "--kmeans_n_init", "20",
                "--ablate_no_genai",
            ],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist (K=16) NO-MC",
            base_tag="ABL_PVFIX_PHENODIST_K16_NOMC",
            script=pheno,
            extra_args=[
                "--pv_tau_months", "60",
                "--k_pheno", "16",
                "--kmeans_n_init", "20",
                "--ablate_no_mc",
            ],
        ),
        Ablation(
            name="PV-FIX + PhenotypeDist (K=16) NO-ZSD",
            base_tag="ABL_PVFIX_PHENODIST_K16_NOZSD",
            script=pheno,
            extra_args=[
                "--pv_tau_months", "60",
                "--k_pheno", "16",
                "--kmeans_n_init", "20",
                "--ablate_no_zsd",
            ],
        ),
    ]

    return abls


# ---------------------------
# Main runner
# ---------------------------
def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--ckpt", type=str, required=True)

    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--k_bins", type=int, default=30)
    ap.add_argument("--mc_samples", type=int, default=20)

    ap.add_argument("--nd", type=int, default=4, help="Decimals for median[IQR] formatting")

    return ap.parse_args()


def main():
    args = parse_args()
    project_root = args.project_root
    seeds = args.seeds

    out_dir = os.path.join(project_root, "Output")
    paper_dir = os.path.join(out_dir, "Paper")
    abl_dir = os.path.join(paper_dir, "Ablations")
    log_dir = os.path.join(paper_dir, "RunLogs")
    ensure_dir(out_dir)
    ensure_dir(abl_dir)
    ensure_dir(log_dir)

    # Build ablation list
    ablations = default_ablations(project_root)

    # Save planned ablations to JSON for traceability
    plan_json = os.path.join(abl_dir, "ablation_plan.json")
    with open(plan_json, "w") as f:
        json.dump([asdict(a) for a in ablations], f, indent=2)

    cmd_log_path = os.path.join(log_dir, "ablations_commands.txt")
    cmd_log = open(cmd_log_path, "w", encoding="utf-8")

    rows_long = []

    for abl in ablations:
        # call existing multiseed runner
        runner = os.path.join(project_root, "Scripts/tier1_4_Gen/run_tier1_4_multiseed.py")

        cmd = [
            sys.executable, runner,
            "--project_root", project_root,
            "--device", args.device,
            "--ckpt", args.ckpt,
            "--script", abl.script,
            "--seeds", seeds,
            "--base_tag", abl.base_tag,
            "--kfold", str(args.kfold),
            "--k_bins", str(args.k_bins),
            "--mc_samples", str(args.mc_samples),
        ] + abl.extra_args

        print("\n[ABL] Running:", " ".join(cmd))
        cmd_log.write(" ".join(cmd) + "\n")
        cmd_log.flush()

        subprocess.run(cmd, check=True)

        # load produced summary CSV
        summary_csv = os.path.join(out_dir, f"summary_multiseed_{abl.base_tag}.csv")
        if not os.path.exists(summary_csv):
            raise RuntimeError(f"Missing expected summary CSV: {summary_csv}")

        df = pd.read_csv(summary_csv)
        df["ablation_name"] = abl.name
        df["ablation_tag"] = abl.base_tag
        rows_long.append(df)

    cmd_log.close()

    # ---- Long results (per-seed)
    df_long = pd.concat(rows_long, ignore_index=True)
    long_csv = os.path.join(abl_dir, "ablation_results_long.csv")
    df_long.to_csv(long_csv, index=False)

    # ---- Aggregate mean±std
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
            "n_seeds": int(pd.to_numeric(g["seed"], errors="coerce").nunique()),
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

    # ---- Median/IQR table (already included as columns, but also keep separate file if you want)
    median_csv = os.path.join(abl_dir, "ablation_summary_median_iqr.csv")
    df_agg[[
        "ablation_tag", "ablation_name", "n_seeds",
        "test_cindex_median_iqr", "oof_meta_cindex_median_iqr"
    ]].to_csv(median_csv, index=False)

    print("\n[OK] Ablation outputs written:")
    print(" -", plan_json)
    print(" -", cmd_log_path)
    print(" -", long_csv)
    print(" -", meanstd_csv)
    print(" -", median_csv)


if __name__ == "__main__":
    main()
