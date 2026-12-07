"""Headless run (no dashboard): trains, streams, compares, and saves plots + CSVs into ./outputs.

Usage:
    python run_cli.py                       # synthetic 10k-row ICU data
    python run_cli.py --data my_icu.csv     # your CSV (needs a SepsisLabel-like column)
    python run_cli.py --data training_setA  # folder of PhysioNet .psv files
"""
import argparse
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from config import Config
from metrics import adaptation_summary, compare, patient_level, utility_table
from pipeline import prepare, run_all, run_all_with_engine
import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="physionet_data" if os.path.isdir("physionet_data") else None,
                    help="folder of .psv files (default: ./physionet_data if it exists, else the built-in synthetic data)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="xgboost", choices=["logreg", "xgboost", "hgb"])
    ap.add_argument("--cost-fn", type=float, default=10.0)
    ap.add_argument("--cost-fp", type=float, default=1.0)
    ap.add_argument("--magnitude", type=float, default=1.0)
    ap.add_argument("--mode", default="under_detect", choices=["under_detect", "over_alert"])
    ap.add_argument("--plan", default="single", choices=["single", "recurring"],
                    help="recurring = regimes alternate (A, B, A, B ...) so warm start has something to reuse")
    ap.add_argument("--segments", type=int, default=4, help="number of regimes for --plan recurring")
    ap.add_argument("--objective", default="cost", choices=["cost", "alarm_budget"])
    ap.add_argument("--budget", type=float, default=10.0, help="alerts per 100 patient-hours for --objective alarm_budget")
    ap.add_argument("--warm", default="on", choices=["on", "off"], help="warm start (memory) or cold restart on every drift")
    ap.add_argument("--order", default="shuffle", choices=["shuffle", "patient"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-stream", type=int, default=20000,
                    help="stream length in rows (0 = use every held-out row). 40k PhysioNet files: try 100000")
    ap.add_argument("--artificial", action="store_true", help="also inject an artificial shift on top of the natural A -> B shift")
    ap.add_argument("--no-history", action="store_true", help="skip the per-patient 6-hour history features")
    ap.add_argument("--window", type=int, default=200, help="drift detector rolling window")
    ap.add_argument("--z", type=float, default=5.0, help="drift detector z threshold (lower = more sensitive)")
    a = ap.parse_args()

    cfg = Config(model_name=a.model, data_path=a.data, cost_fn=a.cost_fn, cost_fp=a.cost_fp, drift_magnitude=a.magnitude,
                 drift_mode=a.mode, stream_plan=a.plan, n_segments=a.segments, objective=a.objective,
                 alarm_budget_per_100h=a.budget, warm_start=(a.warm == "on"), stream_order=a.order, seed=a.seed,
                 max_stream=(a.max_stream or None), artificial_drift=a.artificial, window=a.window, z_thresh=a.z,
                 history_features=not a.no_history)
    b = prepare(cfg)
    print("Dataset:", b.info)
    print(f"Initial threshold (validation-optimised): {b.t0:.2f} | drift cols: {b.drift_cols} | drift starts at step {b.drift_start}")

    df, events, engine = run_all_with_engine(cfg, b)
    os.makedirs(a.out, exist_ok=True)

    print("\nEVENTS")
    for e in events:
        if e["type"] in ("drift", "warm_start", "threshold", "info"):
            print(f"  step {e['step']:>5}: {e['message']}")

    overall = compare(df, cfg)
    post = compare(df, cfg, start=b.drift_start)
    pl = patient_level(df, ordered=(cfg.stream_order == "patient"))
    adapt = adaptation_summary(df, events, cfg)
    print("\nOVERALL\n", overall.to_string())
    print("\nPOST-DRIFT ONLY\n", post.to_string())

    ut = utility_table(df)
    print("\nPATIENT-LEVEL\n", pl.to_string())
    print("\nPHYSIONET CHALLENGE UTILITY (1 = ideal timing, 0 = never alert)\n", ut.to_string())
    print("\nHOW EACH DRIFT WAS HANDLED\n", adapt.to_string(index=False) if len(adapt) else "  (no drift detected)")

    # warm start vs cold restart on the very same stream (scores are fixed, only the adaptation mode differs)
    other = replace(cfg, warm_start=not cfg.warm_start)
    df_o, ev_o = run_all(other, b)
    adapt_o = adaptation_summary(df_o, ev_o, other)
    warm_t, cold_t = (adapt, adapt_o) if cfg.warm_start else (adapt_o, adapt)
    if len(warm_t) and len(cold_t):
        cmp_tbl = pd.DataFrame({
            "Cold restart": {"Mean candidates evaluated per drift": cold_t["Search evals"].mean(),
                             "Mean steps to converge": cold_t["Steps to converge"].mean(),
                             "Post-drift total cost": compare(df if not cfg.warm_start else df_o, cfg, start=b.drift_start).at["Adaptive threshold", "Total cost"]},
            "Warm start": {"Mean candidates evaluated per drift": warm_t["Search evals"].mean(),
                           "Mean steps to converge": warm_t["Steps to converge"].mean(),
                           "Post-drift total cost": compare(df if cfg.warm_start else df_o, cfg, start=b.drift_start).at["Adaptive threshold", "Total cost"]}})
        print("\nWARM vs COLD\n", cmp_tbl.round(1).to_string())
        cmp_tbl.to_csv(f"{a.out}/warm_vs_cold.csv")
        plots.fig_warm_cold(cold_t, warm_t).savefig(f"{a.out}/warm_vs_cold.png", dpi=140)

    pl.to_csv(f"{a.out}/patient_level.csv")
    ut.to_csv(f"{a.out}/physionet_utility.csv")
    adapt.to_csv(f"{a.out}/drift_handling.csv", index=False)
    if cfg.warm_start:
        pd.DataFrame(engine.memory.table()).to_csv(f"{a.out}/drift_memory.csv", index=False)
    drifts = [e for e in events if e["type"] == "drift" and e.get("explain")]
    pd.DataFrame([{"step": e["step"], **x} for e in drifts for x in e["explain"]]).to_csv(f"{a.out}/drift_explanations.csv", index=False)
    if drifts:
        plots.fig_drift_features(drifts[0]["explain"], f"Features that shifted at step {drifts[0]['step']}").savefig(
            f"{a.out}/drift_features_first.png", dpi=140)
    df.to_csv(f"{a.out}/stream_results.csv", index=False)
    overall.to_csv(f"{a.out}/metrics_overall.csv")
    post.to_csv(f"{a.out}/metrics_post_drift.csv")
    for name, fig in {
        "risk_stream": plots.fig_risk_stream(df, events, b.drift_points, last_n=len(df)),
        "threshold_history": plots.fig_threshold_history(df, events, b.drift_points),
        "cumulative_cost": plots.fig_cumulative_cost(df, events, b.drift_points),
        "rolling_metrics": plots.fig_rolling(df, events, b.drift_points),
        "comparison_post_drift": plots.fig_bars(post, "Post-drift: Fixed vs Adaptive"),
    }.items():
        fig.savefig(f"{a.out}/{name}.png", dpi=140)
    print(f"\nSaved results + plots to ./{a.out}/")


if __name__ == "__main__":
    main()
