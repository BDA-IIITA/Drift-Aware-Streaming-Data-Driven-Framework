"""Multi-seed validation: Fixed vs Adaptive-cold vs Adaptive-warm over several random seeds.

Each seed re-splits the patients, retrains the model and rebuilds the stream, so the spread you see reflects
more than one lucky split. Results are written to ./outputs/experiments/.

Usage:
    python run_experiments.py --data physionet_data --seeds 5 --plan recurring --model hgb
    python run_experiments.py --objective alarm_budget --budget 10 --seeds 5
"""
import argparse
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from config import Config
from metrics import adaptation_summary, compare, patient_level, utility_table
from pipeline import prepare, run_all


def one_seed(cfg: Config, seed: int, source=None):
    cfg = replace(cfg, seed=seed)
    b = prepare(cfg, source)
    rows, start = [], b.drift_points[0]
    for policy, key, warm in (("Fixed threshold", "Fixed threshold", None),
                              ("Adaptive (cold restart)", "Adaptive threshold", False),
                              ("Adaptive (warm start)", "Adaptive threshold", True)):
        c = cfg if warm is None else replace(cfg, warm_start=warm)
        df, ev = run_all(c, b)
        post = compare(df, c, start=start).loc[key]
        pl = patient_level(df, ordered=(c.stream_order == "patient")).loc[key]
        ad = adaptation_summary(df, ev, c) if warm is not None else pd.DataFrame()
        rows.append({"seed": seed, "policy": policy, "drifts detected": int(sum(e["type"] == "drift" for e in ev)),
                     "Total cost": post["Total cost"], "FP": post["FP"], "FN": post["FN"],
                     "Alerts/100h": post["Alerts/100h"], "Missed-sepsis rate": post["Missed-sepsis rate"],
                     "Patient sensitivity": pl["Patient sensitivity"],
                     "Normalized utility": utility_table(df).loc[key, "Normalized utility"],
                     "False-alarm patients": pl["False-alarm patients"],
                     "Search evals / drift": float(ad["Search evals"].mean()) if len(ad) else np.nan,
                     "Steps to converge": float(ad["Steps to converge"].mean()) if len(ad) else np.nan})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="physionet_data" if os.path.isdir("physionet_data") else None,
                    help="folder of .psv files (default: ./physionet_data if it exists, else the built-in synthetic data)")
    ap.add_argument("--out", default="outputs/experiments")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--model", default="hgb", choices=["logreg", "xgboost", "hgb"])
    ap.add_argument("--plan", default="recurring", choices=["single", "recurring"])
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--objective", default="cost", choices=["cost", "alarm_budget"])
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--order", default="shuffle", choices=["shuffle", "patient"])
    ap.add_argument("--artificial", action="store_true", help="also inject an artificial shift on top")
    ap.add_argument("--no-history", action="store_true", help="skip the per-patient 6-hour history features")
    ap.add_argument("--max-stream", type=int, default=20000, help="stream length in rows (0 = every held-out row)")
    a = ap.parse_args()

    cfg = Config(data_path=a.data, model_name=a.model, stream_plan=a.plan, n_segments=a.segments, objective=a.objective,
                 alarm_budget_per_100h=a.budget, stream_order=a.order, artificial_drift=a.artificial,
                 max_stream=(a.max_stream or None), history_features=not a.no_history)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for k in range(a.seeds):
        seed = 42 + k
        print(f"seed {seed} ...", flush=True)
        rows += one_seed(cfg, seed)
    raw = pd.DataFrame(rows)
    raw.to_csv(f"{a.out}/per_seed.csv", index=False)

    metrics = [c for c in raw.columns if c not in ("seed", "policy")]
    g = raw.groupby("policy", sort=False)[metrics]
    mean, sd = g.mean(), g.std(ddof=1)
    summary = mean.round(3).astype(str) + " ± " + sd.round(3).fillna(0).astype(str)
    summary.to_csv(f"{a.out}/summary_mean_sd.csv")
    print(f"\nMEAN ± SD over {a.seeds} seeds (post-first-drift)\n", summary.T.to_string())

    # paired difference warm - cold per seed, so a lucky split cannot flatter either mode
    wide = raw.pivot(index="seed", columns="policy")
    for m in ("Total cost", "Search evals / drift", "Steps to converge"):
        d = wide[m]["Adaptive (warm start)"] - wide[m]["Adaptive (cold restart)"]
        print(f"warm - cold, {m}: mean {d.mean():+.2f}, warm better in {(d < 0).sum()}/{len(d)} seeds")


if __name__ == "__main__":
    main()
