"""Central configuration for DRIFT-SEPSIS."""
from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    data_path: Optional[str] = None
    seed: int = 42
    train_frac: float = 0.50
    val_frac: float = 0.20
    max_stream: Optional[int] = 20000

    split_mode: str = "set_shift"
    artificial_drift: bool = False
    stream_order: str = "shuffle"        # "shuffle": rows shuffled -> independent samples, the drift detector's z-test is valid
                                         # "patient": patient after patient in time order. Realistic, but a 200-row window
                                         #            then holds only ~5 patients, so the detector needs far larger
                                         #            windows (and misses/false-fires with the defaults)

    # ---- per-patient history features (causal trends from the patient's own past hours)
    history_features: bool = True
    history_hours: int = 6               # look-back for the trend / smoothed-level features

    # ---- stream plan: one drift, or alternating regimes (A, B, A, B ...) so past knowledge can be reused
    stream_plan: str = "single"          # "single" | "recurring"
    n_segments: int = 4                  # recurring: number of alternating regimes in the stream

    # XGBoost is the primary candidate; compare with logreg and hgb.
    model_name: str = "xgboost"

    cost_fp: float = 1.0
    cost_fn: float = 10.0

    # ---- what the threshold optimiser aims for
    objective: str = "cost"              # "cost": minimise C_FP*FP + C_FN*FN
                                         # "alarm_budget": catch as much sepsis as possible while alerts per
                                         #                 100 patient-hours stay under the budget below
    alarm_budget_per_100h: float = 10.0  # alarm-fatigue cap (each stream row = one patient-hour)

    drift_start_frac: float = 0.50
    drift_magnitude: float = 1.0
    drift_n_features: int = 4
    drift_mode: str = "under_detect"
    drift_ramp: int = 0

    window: int = 200
    ref_size: int = 500
    z_thresh: float = 5.0
    min_shift_sd: float = 0.30
    cooldown: int = 300
    cluster_correction: bool = True      # correct the z-test for correlated rows of the same patient

    opt_window: int = 1000
    refine_after: int = 250
    min_positives: int = 3

    high_risk_voice_gap: int = 150

    # ---- warm start + drift memory ---------------------------------------
    warm_start: bool = True              # True : reuse past knowledge (memory bank + local search around it)
                                         # False: cold restart on every drift (full grid search from scratch)
    memory_match_dist: float = 0.5       # max regime-signature distance for a "known regime" (in reference SDs)
    memory_sig_window: int = 100         # rows used to describe the current regime
    warm_radius: float = 0.08            # first search window around the warm-start threshold (+/-)
    convergence_tol: float = 0.03        # "converged" = threshold within this of where it finally settles

    # ---- explainable drift -------------------------------------------------
    explain_top_k: int = 5               # features named in each drift message

    # Performance controls for a 16 GB RAM CPU machine.
    xgb_n_jobs: int = 4
    prediction_batch_size: int = 2048
    parquet_compression: str = "snappy"
    parquet_cache: bool = True
    bundle_cache: bool = True            # cache prepared features + trained model next to the data (first run builds it, later runs load in seconds)
