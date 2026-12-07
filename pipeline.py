"""End-to-end preparation and evaluation pipeline."""
import hashlib
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import Config
from data_utils import (CACHE_DIR_NAME, HISTORY_VITALS, PHYSIO_CLINICAL, PHYSIO_DISPLAY, PatientPool, build_feature_frame,
                        detect_columns, inject_drift, load_dataset, split_by_set, split_indices)
from metrics import add_cost_columns
from model import driver_weights, predict_in_batches, train_model
from stream_engine import StreamEngine
from threshold_optimizer import find_threshold


@dataclass
class Bundle:
    model: object
    t0: float
    scores: np.ndarray
    labels: np.ndarray
    patients: np.ndarray
    observed: pd.DataFrame
    show_cols: List[str]
    drift_start: int
    drift_cols: List[str]
    info: dict
    drift_points: List[int] = field(default_factory=list)      # every true regime change (recurring plan has several)
    explain_X: Optional[np.ndarray] = None                     # stream features used to explain drift
    feature_names: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Core cache: the slow, deterministic part of prepare() (read PSV/Parquet -> features -> split -> train model)
# is saved next to the PhysioNet folder. The first Start builds it once; every later Start with the same
# data + model/split settings loads it in a few seconds. Stream plan / drift / detector sliders do NOT
# invalidate it, because the stream is rebuilt live from the cached tables (that part is cheap).
# ---------------------------------------------------------------------------------------------
CORE_VERSION = 1
_CORE_FIELDS = ("seed", "train_frac", "val_frac", "split_mode", "history_features", "history_hours",
                "model_name", "objective", "cost_fp", "cost_fn", "alarm_budget_per_100h", "min_positives")
MAX_CORE_FILES = 3


def _walk_psv(folder):
    """Yield (relative path, size, mtime_ns) for every .psv file, using scandir (no extra stat calls on Windows)."""
    stack = [folder]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(os.scandir(cur), key=lambda e: e.name)
        except OSError:
            continue
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                if e.name != CACHE_DIR_NAME:
                    stack.append(e.path)
            elif e.name.lower().endswith(".psv"):
                st = e.stat()
                yield os.path.relpath(e.path, folder), st.st_size, st.st_mtime_ns


def _core_cache_path(cfg: Config, folder: str) -> str:
    h = hashlib.sha1()
    h.update(f"core-v{CORE_VERSION}".encode())
    for rel, size, mtime in _walk_psv(folder):
        h.update(f"{rel}|{size}|{mtime}\n".encode())
    for name in _CORE_FIELDS:
        h.update(f"{name}={getattr(cfg, name, None)!r};".encode())
    cache_dir = os.path.join(folder, CACHE_DIR_NAME)
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"core_{h.hexdigest()[:20]}.pkl")


def _load_core(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as handle:
            core = pickle.load(handle)
        return core if isinstance(core, dict) and core.get("version") == CORE_VERSION else None
    except Exception:
        return None            # corrupt / incompatible cache -> just rebuild


def _save_core(path, core):
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as handle:
            pickle.dump(core, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        olds = sorted((f for f in os.listdir(os.path.dirname(path)) if f.startswith("core_") and f.endswith(".pkl")),
                      key=lambda f: os.path.getmtime(os.path.join(os.path.dirname(path), f)), reverse=True)
        for name in olds[MAX_CORE_FILES:]:
            try:
                os.remove(os.path.join(os.path.dirname(path), name))
            except OSError:
                pass
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass               # a cache that cannot be written must never break the app


def _build_core(cfg: Config, src, progress_callback=None) -> dict:
    """Load data, build features, split patients, train the model (the slow part)."""
    note = (lambda stage, frac, msg: progress_callback(stage, frac, msg)) if progress_callback is not None else (lambda *a: None)
    if src is None:
        try:
            from generate_synthetic_data import generate_synthetic_icu   # only needed for the built-in demo data
        except ModuleNotFoundError as exc:
            raise FileNotFoundError("No data path was given and generate_synthetic_data.py is missing. "
                                    "Pass your PhysioNet folder, e.g. --data physionet_data") from exc
        df = generate_synthetic_icu(10_000)
    else:
        df = load_dataset(src, use_cache=cfg.parquet_cache, compression=cfg.parquet_compression, progress_callback=progress_callback)

    note("preprocessing", 0.05, "Detecting labels and preparing features (1/3: per-patient history features)...")
    n_rows = len(df)
    sets = df.pop("Set").astype(str).to_numpy() if "Set" in df.columns else None
    label_col, id_col = detect_columns(df)
    X, y, ids = build_feature_frame(df, label_col, id_col, history=cfg.history_features, history_hours=cfg.history_hours)
    del df
    ids = np.asarray(ids) if ids is not None else None

    note("preprocessing", 0.4, "Preparing features (2/3: splitting patients)...")
    by_set = (cfg.split_mode == "set_shift" and sets is not None and ids is not None
              and (sets == "A").any() and (sets == "B").any())
    st = np.empty(0, dtype=int)
    st_a = st_b = None
    if by_set:
        tr, va, st_a, st_b = split_by_set(ids, sets, cfg.train_frac, cfg.val_frac, cfg.seed)
    else:
        tr, va, st = split_indices(len(X), ids, cfg.train_frac, cfg.val_frac, cfg.seed)

    note("preprocessing", 0.7, "Preparing features (3/3: imputing missing values)...")
    # Fit imputation statistics only on training rows.
    Xtr = X.iloc[tr]
    med = Xtr.median().fillna(0.0)
    X = X.fillna(med)
    keep_cols = X.iloc[tr].std().fillna(0.0)
    X = X.loc[:, keep_cols > 0]
    if X.shape[1] == 0:
        raise ValueError("No usable numeric features remain after preprocessing.")
    Xtr = X.iloc[tr]                                    # taken ONCE (the old code re-copied it for every column)

    note("training", 0.0, f"Training {cfg.model_name} on {len(tr):,} rows...")
    model = train_model(Xtr, y[tr], cfg.seed, cfg.model_name, cfg.xgb_n_jobs)
    val_scores = predict_in_batches(model, X.iloc[va], cfg.prediction_batch_size)
    auc = roc_auc_score(y[va], val_scores) if len(np.unique(y[va])) > 1 else float("nan")
    t0 = find_threshold(val_scores, y[va], cfg, 0.5, min_positives=1).threshold   # same objective as the stream

    coef = driver_weights(model, Xtr, y[tr])
    feat_std = Xtr.std()
    smoothed = {f"{c}_m{cfg.history_hours}" for c in HISTORY_VITALS}      # smoothed vitals shift together with the raw vitals
    clinical = [c for c in X.columns if c in PHYSIO_CLINICAL or c in smoothed]
    continuous = [c for c in (clinical or list(X.columns)) if Xtr[c].nunique() > 10]

    return {"version": CORE_VERSION, "X": X, "y": y, "ids": ids, "by_set": bool(by_set),
            "tr_n": len(tr), "va_n": len(va), "st": st, "st_a": st_a, "st_b": st_b,
            "model": model, "auc": auc, "t0": t0, "coef": coef, "feat_std": feat_std, "continuous": continuous,
            "label_col": label_col, "id_col": id_col, "n_rows": n_rows, "prevalence": float(y.mean()),
            "patients": int(pd.Series(ids).nunique()) if ids is not None else None}


def prepare(cfg: Config, source=None, progress_callback=None) -> Bundle:
    src = source if source is not None else cfg.data_path
    use_cache = bool(getattr(cfg, "bundle_cache", True)) and isinstance(src, (str, os.PathLike)) and os.path.isdir(src)
    cache_path, core = None, None
    if use_cache:
        if progress_callback is not None:
            progress_callback("loading", 0.02, "Checking for a prepared-data cache...")
        cache_path = _core_cache_path(cfg, os.fspath(src))
        core = _load_core(cache_path)
        if core is not None and progress_callback is not None:
            progress_callback("loading", 1.0, "Loaded prepared data and trained model from cache.")
    if core is None:
        core = _build_core(cfg, src, progress_callback)
        if cache_path:
            _save_core(cache_path, core)

    X, y, ids, by_set = core["X"], core["y"], core["ids"], core["by_set"]
    model, auc, t0 = core["model"], core["auc"], core["t0"]
    st, st_a, st_b = core["st"], core["st_a"], core["st_b"]
    label_col, id_col = core["label_col"], core["id_col"]
    coef, feat_std, continuous = core["coef"], core["feat_std"], core["continuous"]

    # ---- build the stream from WHOLE patients (complete time series -> valid patient-level metrics)
    rng = np.random.default_rng(cfg.seed)
    recurring = cfg.stream_plan == "recurring" and int(cfg.n_segments) >= 2
    n_seg = int(cfg.n_segments)
    cap = int(cfg.max_stream) if cfg.max_stream else None
    active_mask, drift_points = None, None
    if by_set:
        assert st_a is not None and st_b is not None
        pool_a, pool_b = PatientPool(st_a, ids, rng), PatientPool(st_b, ids, rng)
        if recurring:
            # alternate set A, set B, set A, set B ... ; every regime gets an equal share of the stream
            n_a, n_b = (n_seg + 1) // 2, n_seg // 2
            target = (cap // n_seg) if cap else min(pool_a.total // n_a, pool_b.total // n_b)
            parts = [(pool_a if k % 2 == 0 else pool_b).take(target, cfg.stream_order) for k in range(n_seg)]
        else:
            half = max(1, cap // 2) if cap else None
            parts = [pool_a.take(half, cfg.stream_order), pool_b.take(half, cfg.stream_order)]
    else:
        pool = PatientPool(st, ids, rng)
        if recurring:
            target = (cap // n_seg) if cap else max(1, len(st) // n_seg)
            parts = [pool.take(target, cfg.stream_order) for _ in range(n_seg)]
        else:
            parts = [pool.take(cap, cfg.stream_order)]
    if any(len(q) == 0 for q in parts):
        raise ValueError("Not enough held-out patients for this stream plan; lower n_segments or max_stream.")
    st = np.concatenate(parts)
    bounds = np.cumsum([len(q) for q in parts])[:-1].tolist()          # where one regime ends and the next begins
    if by_set or recurring:
        drift_points = bounds
        drift_start = drift_points[0]
        if recurring or not by_set:
            active_mask = np.repeat(np.arange(len(parts)) % 2 == 1, [len(q) for q in parts])
    else:
        drift_start = int(len(st) * cfg.drift_start_frac)
    if drift_points is None:
        drift_points = [drift_start]

    Xs = X.iloc[st].reset_index(drop=True)
    ys = y[st]
    ps = ids[st] if ids is not None else np.arange(len(st)).astype(str)

    if cfg.artificial_drift or not by_set:
        Xd, drift_cols = inject_drift(Xs, coef, feat_std, continuous, drift_start,
                                      cfg.drift_magnitude, cfg.drift_n_features,
                                      cfg.drift_mode, cfg.drift_ramp, active=active_mask)
    else:
        Xd, drift_cols = Xs, []

    if progress_callback is not None:
        progress_callback("prediction", 0.0, f"Scoring {len(Xd):,} stream rows in batches...")
    scores = predict_in_batches(model, Xd, cfg.prediction_batch_size)
    show: List[str] = [c for c in PHYSIO_DISPLAY if c in X.columns]
    if not show:
        show = [str(c) for c in coef.reindex(continuous).abs().sort_values(ascending=False).head(6).index]

    info = {"rows": core["n_rows"], "features": X.shape[1], "label_col": label_col, "id_col": id_col,
            "train": core["tr_n"], "val": core["va_n"], "stream": len(Xs), "val_auc": auc,
            "prevalence": core["prevalence"], "t0": t0, "model": cfg.model_name,
            "split_mode": "set_shift" if by_set else "random",
            "patients": core["patients"],
            "objective": cfg.objective, "stream_plan": "recurring" if recurring else "single",
            "drift_points": drift_points}
    if progress_callback is not None:
        progress_callback("complete", 1.0, "Preparation complete. Ready to start the stream.")
    feature_names = list(X.columns)
    return Bundle(model, t0, scores, ys, ps, Xd, show, drift_start, drift_cols, info,
                  drift_points=drift_points, explain_X=Xd[feature_names].to_numpy(dtype=np.float32),
                  feature_names=feature_names)


def make_engine(cfg: Config, bundle: Bundle) -> StreamEngine:
    """Engine wired with the stream features, so every drift event can say which measurements shifted."""
    return StreamEngine(bundle.scores, bundle.labels, bundle.patients, cfg, bundle.t0, bundle.drift_start,
                        features=bundle.explain_X, feature_names=bundle.feature_names)


def run_all_with_engine(cfg: Config, bundle: Bundle) -> Tuple[pd.DataFrame, list, StreamEngine]:
    """Run the whole stream; returns (results DataFrame, events list, engine). The engine holds the drift memory."""
    engine = make_engine(cfg, bundle)
    records, events = [], []
    for row in engine.stream():
        events.extend(row["events"])
        records.append({k: v for k, v in row.items() if k != "events"})
    result = pd.DataFrame.from_records(records)
    if "ICULOS" in bundle.observed.columns:
        result["iculos"] = bundle.observed["ICULOS"].to_numpy()
    return add_cost_columns(result, cfg), events, engine


def run_all(cfg: Config, bundle: Bundle) -> Tuple[pd.DataFrame, list]:
    """Run the whole stream at once; returns (results DataFrame, events list)."""
    df, events, _ = run_all_with_engine(cfg, bundle)
    return df, events
