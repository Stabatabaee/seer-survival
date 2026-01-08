#!/usr/bin/env python3
import sys
import json
import csv
import argparse
import subprocess
from pathlib import Path
from statistics import mean, pstdev

def parse_args():
    p = argparse.ArgumentParser(
        description="Run a Tier1.4 single-seed script across multiple seeds and summarize results."
    )
    p.add_argument("--project_root", default=".")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--base_tag", required=True)
    p.add_argument("--script", required=True)

    # wrapper defaults (only passed if supported by target script)
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--k_bins", type=int, default=30)
    p.add_argument("--mc_samples", type=int, default=20)

    # common ablation toggles (only passed if supported)
    p.add_argument("--ablate_no_genai", action="store_true")
    p.add_argument("--ablate_no_mc", action="store_true")
    p.add_argument("--ablate_no_zsd", action="store_true")
    p.add_argument("--ablate_no_meta", action="store_true")
    p.add_argument("--no_meta_strategy", choices=["meanrank", "bestbase"], default="meanrank")

    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--bootstrap_B", type=int, default=200)

    args, unknown = p.parse_known_args()
    return args, unknown

def _seed_list(seeds_str: str):
    out = []
    for s in seeds_str.split(","):
        s = s.strip()
        if s:
            out.append(int(s))
    if not out:
        raise ValueError("No seeds provided")
    return out

def _safe_read_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def _get_supported_flags(script_path: str):
    """
    Ask the target script for --help and parse which flags it supports.
    Cheap + robust vs hardcoding.
    """
    try:
        r = subprocess.run(
            [sys.executable, script_path, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        help_txt = r.stdout + "\n" + r.stderr
    except Exception as e:
        print(f"[driver] WARNING: could not query --help for {script_path}: {e}")
        return set()

    supported = set()
    for line in help_txt.splitlines():
        line = line.strip()
        if line.startswith("--"):
            # grab first token like --kfold
            tok = line.split()[0]
            if tok.startswith("--"):
                supported.add(tok)
        # argparse often prints like: [--kfold KFOLD]
        if "--" in line:
            parts = line.replace("[", " ").replace("]", " ").split()
            for p in parts:
                if p.startswith("--"):
                    supported.add(p)
    return supported

def _maybe_add(cmd, supported, flag, value=None):
    if not supported or flag in supported:
        # if supported set is empty, fall back to always passing (best effort)
        if value is None:
            cmd.append(flag)
        else:
            cmd += [flag, str(value)]
    return cmd

def main():
    args, unknown = parse_args()
    seeds = _seed_list(args.seeds)

    project_root = Path(args.project_root)
    script_path = str(Path(args.script))
    ckpt_path = str(Path(args.ckpt))

    out_dir = project_root / "Output"
    out_dir.mkdir(parents=True, exist_ok=True)

    supported = _get_supported_flags(script_path)
    if supported:
        print(f"[driver] Detected {len(supported)} supported flags from target script (--help).")

    rows = []
    for seed in seeds:
        run_tag = f"{args.base_tag}_seed{seed}"

        cmd = [sys.executable, script_path]

        # core args: only pass if supported
        cmd = _maybe_add(cmd, supported, "--device", args.device)
        cmd = _maybe_add(cmd, supported, "--project_root", str(project_root))
        cmd = _maybe_add(cmd, supported, "--ckpt", ckpt_path)
        cmd = _maybe_add(cmd, supported, "--kfold", args.kfold)
        cmd = _maybe_add(cmd, supported, "--k_bins", args.k_bins)          # <-- now conditional
        cmd = _maybe_add(cmd, supported, "--mc_samples", args.mc_samples)
        cmd = _maybe_add(cmd, supported, "--seed", seed)
        cmd = _maybe_add(cmd, supported, "--save_tag", run_tag)

        # ablation toggles (conditional)
        if args.ablate_no_genai:
            cmd = _maybe_add(cmd, supported, "--ablate_no_genai")
        if args.ablate_no_mc:
            cmd = _maybe_add(cmd, supported, "--ablate_no_mc")
        if args.ablate_no_zsd:
            cmd = _maybe_add(cmd, supported, "--ablate_no_zsd")
        if args.ablate_no_meta:
            cmd = _maybe_add(cmd, supported, "--ablate_no_meta")
            cmd = _maybe_add(cmd, supported, "--no_meta_strategy", args.no_meta_strategy)

        if args.bootstrap:
            cmd = _maybe_add(cmd, supported, "--bootstrap")
            cmd = _maybe_add(cmd, supported, "--bootstrap_B", args.bootstrap_B)

        # forward any extra args untouched (pv_tau_months, te params, etc.)
        cmd += unknown

        print(f"[driver] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        metrics_path = out_dir / f"tier1_4_xgbstack_metrics_{run_tag}.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Expected metrics not found: {metrics_path}")

        m = _safe_read_json(str(metrics_path))
        test_ci = m.get("test_cindex", m.get("test_c_index", None))
        oof_ci = m.get("oof_meta_cindex", m.get("oof_cindex", m.get("oof_c_index", None)))
        genai_mode = m.get("genai_mode", None)

        if test_ci is None:
            raise KeyError(f"Could not find test c-index in {metrics_path}. Keys={list(m.keys())}")
        if oof_ci is None:
            oof_ci = float("nan")

        rows.append({
            "seed": seed,
            "run_tag": run_tag,
            "test_cindex": float(test_ci),
            "oof_cindex": float(oof_ci),
            "genai_mode": genai_mode,
            "metrics_path": str(metrics_path),
        })

    summary_csv = out_dir / f"summary_multiseed_{args.base_tag}.csv"
    summary_json = out_dir / f"summary_multiseed_{args.base_tag}.json"

    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "run_tag", "test_cindex", "oof_cindex", "genai_mode", "metrics_path"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    test_vals = [r["test_cindex"] for r in rows]
    oof_vals = [r["oof_cindex"] for r in rows if r["oof_cindex"] == r["oof_cindex"]]

    agg = {
        "base_tag": args.base_tag,
        "n_seeds": len(rows),
        "test_cindex": {
            "mean": float(mean(test_vals)),
            "std": float(pstdev(test_vals)) if len(test_vals) > 1 else 0.0,
            "values": test_vals,
        },
        "oof_cindex": {
            "mean": float(mean(oof_vals)) if oof_vals else None,
            "std": float(pstdev(oof_vals)) if len(oof_vals) > 1 else (0.0 if oof_vals else None),
            "values": oof_vals,
        },
        "rows": rows,
        "script": script_path,
        "ckpt": ckpt_path,
        "unknown_forwarded_args": unknown,
        "detected_supported_flags_count": len(supported),
    }

    with open(summary_json, "w") as f:
        json.dump(agg, f, indent=2)

    print("\n[driver] Wrote:")
    print(f" - {summary_csv}")
    print(f" - {summary_json}\n")

    print("[driver] Aggregate:")
    print(f" test C-index mean±std = {agg['test_cindex']['mean']} ± {agg['test_cindex']['std']}")
    if agg["oof_cindex"]["mean"] is not None:
        print(f"  oof C-index mean±std = {agg['oof_cindex']['mean']} ± {agg['oof_cindex']['std']}")

if __name__ == "__main__":
    main()
