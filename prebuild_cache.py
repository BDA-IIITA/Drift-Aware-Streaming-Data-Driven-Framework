"""Warm the DRIFT-SEPSIS cache BEFORE the demo / final presentation.

    python prebuild_cache.py D:\\drift_sepsis\\physionet_data

Builds (once) the Parquet shards, the per-patient features and the trained model, and saves them inside
<data folder>\\_drift_sepsis_parquet_cache. After that, pressing Start in the dashboard loads in a few seconds.

The cache is keyed by the data files + these settings, so run it with the SAME choices you will pick in the
sidebar (defaults below match the sidebar defaults):
    --model xgboost|logreg|hgb      --split natural|random      --no-history      --objective cost|alarm_budget
Changing stream length, drift sliders, detector settings or warm-start does NOT need a rebuild.
"""
import argparse
import time

from config import Config
from pipeline import prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the PhysioNet .psv files (sets A and B)")
    ap.add_argument("--model", default="xgboost", choices=["xgboost", "logreg", "hgb"])
    ap.add_argument("--split", default="natural", choices=["natural", "random"])
    ap.add_argument("--no-history", action="store_true", help="turn off the 6-hour history features")
    ap.add_argument("--objective", default="cost", choices=["cost", "alarm_budget"])
    args = ap.parse_args()

    cfg = Config(model_name=args.model, split_mode="set_shift" if args.split == "natural" else "random",
                 history_features=not args.no_history, objective=args.objective)
    t0 = time.time()

    def show(stage, fraction, message):
        print(f"[{time.time() - t0:7.1f}s] {stage:13s} {message}", flush=True)

    bundle = prepare(cfg, args.folder, progress_callback=show)
    print(f"\nDone in {time.time() - t0:.1f}s | patients={bundle.info['patients']:,} rows={bundle.info['rows']:,} "
          f"val AUC={bundle.info['val_auc']:.3f}")
    print("Cache is ready: start the app (streamlit run app.py) and press Start.")


if __name__ == "__main__":
    main()
