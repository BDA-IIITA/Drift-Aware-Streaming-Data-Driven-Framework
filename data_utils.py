"""Data loading, preprocessing, splitting and artificial drift injection.

PhysioNet folders are cached as Parquet shards. The cache is refreshed per source
file using size + modification time, so newly downloaded patients are added
without reparsing unchanged PSV files. The current modeling pipeline still
materializes the selected tabular dataset in memory.
"""
import glob
import hashlib
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

ID_CANDIDATES = ["patient_id", "patientid", "patient", "subject_id", "stay_id", "icustay_id", "pid", "id"]
LABEL_CANDIDATES = ["sepsislabel", "sepsis_label", "sepsis", "label", "target", "y", "is_sepsis",
                    "sepsis_flag", "sepsis_onset", "outcome"]

CACHE_DIR_NAME = "_drift_sepsis_parquet_cache"
MANIFEST_NAME = "_manifest.json"
CACHE_VERSION = 2
FILES_PER_SHARD = 50

PHYSIO_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
PHYSIO_LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
               "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
               "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
PHYSIO_CLINICAL = PHYSIO_VITALS + PHYSIO_LABS
PHYSIO_DISPLAY = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]


def _read_psv(path):
    frame = pd.read_csv(path, sep="|", engine="c")
    stem = Path(path).stem
    frame["Patient_ID"] = stem
    frame["Set"] = "B" if stem.lower().startswith("p1") else "A"
    return frame


def _notify(progress_callback, stage, fraction, message):
    if progress_callback is not None:
        try:
            progress_callback(stage, float(max(0.0, min(1.0, fraction))), message)
        except Exception:
            # A UI progress callback must never break data preparation.
            pass


def _load_psv_folder(folder: str, use_cache=True, compression="snappy",
                     progress_callback=None) -> pd.DataFrame:
    """Load PSV files using larger Parquet shards instead of thousands of tiny files.

    Cache invalidation is per group of FILES_PER_SHARD patients. If any file in a
    group changes, only that group's shard is rebuilt. The final DataFrame is still
    materialized because the current training/splitting pipeline expects pandas.
    """
    files = sorted(glob.glob(os.path.join(folder, "**", "*.psv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .psv files found in {folder}")

    cache_dir = os.path.join(folder, CACHE_DIR_NAME)
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, MANIFEST_NAME)
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            old_manifest = json.load(handle)
    except (OSError, ValueError, TypeError):
        old_manifest = {}

    # Include the cache version and batch membership in each shard key.
    file_info = []
    for path in files:
        rel = os.path.relpath(path, folder)
        stat = os.stat(path)
        file_info.append({
            "path": path,
            "rel": rel,
            "signature": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        })

    batches = [file_info[i:i + FILES_PER_SHARD]
               for i in range(0, len(file_info), FILES_PER_SHARD)]
    new_manifest = {
        "version": CACHE_VERSION,
        "files": {item["rel"]: item["signature"] for item in file_info},
        "shards": {},
    }
    frames = []
    total = len(batches)

    for batch_no, batch in enumerate(batches, start=1):
        batch_payload = {
            "version": CACHE_VERSION,
            "files": [(item["rel"], item["signature"]) for item in batch],
        }
        batch_key = hashlib.sha1(
            json.dumps(batch_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        shard_path = os.path.join(cache_dir, f"batch_{batch_key}.parquet")
        new_manifest["shards"][batch_key] = [item["rel"] for item in batch]

        cached = False
        if use_cache and old_manifest.get("version") == CACHE_VERSION and os.path.exists(shard_path):
            try:
                frame = pd.read_parquet(shard_path)
                cached = True
            except Exception:
                frame = None

        if not cached:
            batch_frames = [_read_psv(item["path"]) for item in batch]
            frame = pd.concat(batch_frames, ignore_index=True, copy=False)
            del batch_frames
            if use_cache:
                try:
                    frame.to_parquet(shard_path, index=False, compression=compression)
                except (ImportError, OSError, ValueError) as exc:
                    raise RuntimeError(
                        "Could not write the Parquet cache. Install/upgrade pyarrow "
                        "(`pip install -U pyarrow`) or disable Parquet caching."
                    ) from exc

        frames.append(frame)
        action = "Loaded cached batch" if cached else "Built cache batch"
        _notify(progress_callback, "loading", batch_no / total,
                f"{action} {batch_no}/{total} ({min(batch_no * FILES_PER_SHARD, len(files))}/{len(files)} patient files)")

    if use_cache:
        # Remove obsolete shards only after all current batches have been read.
        valid_shards = set(new_manifest["shards"])
        for name in os.listdir(cache_dir):
            if name.startswith("batch_") and name.endswith(".parquet"):
                key = name[len("batch_"):-len(".parquet")]
                if key not in valid_shards:
                    try:
                        os.remove(os.path.join(cache_dir, name))
                    except OSError:
                        pass
        try:
            temp_manifest = manifest_path + ".tmp"
            with open(temp_manifest, "w", encoding="utf-8") as handle:
                json.dump(new_manifest, handle)
            os.replace(temp_manifest, manifest_path)
        except OSError:
            pass

    _notify(progress_callback, "loading", 1.0, "Combining cached batches into the modeling table...")
    result = pd.concat(frames, ignore_index=True, copy=False)
    del frames
    return result


def load_dataset(src, use_cache: bool = True, compression="snappy",
                 progress_callback=None) -> pd.DataFrame:
    """Load CSV/PSV files, multiple uploaded PSV files, or a folder of PhysioNet PSV files.

    Uploaded PSV files get a patient ID from their filename (matching the on-disk
    PhysioNet loader), and set A/B metadata from the p0/p1 filename prefix.
    """
    if isinstance(src, (str, os.PathLike)) and os.path.isdir(src):
        return _load_psv_folder(os.fspath(src), use_cache=use_cache,
                                compression=compression,
                                progress_callback=progress_callback)

    if isinstance(src, (list, tuple)):
        if not src:
            raise ValueError("No input files were supplied.")
        frames = []
        total = len(src)
        for i, item in enumerate(src):
            name = getattr(item, "name", "")
            sep = "|" if str(name).lower().endswith(".psv") else ","
            item.seek(0) if hasattr(item, "seek") else None
            part = pd.read_csv(item, sep=sep, engine="c")
            if str(name).lower().endswith(".psv"):
                stem = Path(str(name)).stem
                part["Patient_ID"] = stem
                part["Set"] = "B" if stem.lower().startswith("p1") else "A"
            frames.append(part)
            _notify(progress_callback, "loading", (i + 1) / total,
                    f"Loaded {i + 1:,}/{total:,} uploaded files...")
        return pd.concat(frames, ignore_index=True, sort=False)

    _notify(progress_callback, "loading", 0.1, "Reading input file...")
    name = src if isinstance(src, str) else getattr(src, "name", "")
    sep = "|" if str(name).lower().endswith(".psv") else ","
    if hasattr(src, "seek"):
        src.seek(0)
    frame = pd.read_csv(src, sep=sep, engine="c")
    if str(name).lower().endswith(".psv") and "Patient_ID" not in frame.columns:
        stem = Path(str(name)).stem
        frame["Patient_ID"] = stem
        frame["Set"] = "B" if stem.lower().startswith("p1") else "A"
    _notify(progress_callback, "loading", 1.0, "Input file loaded.")
    return frame


def _norm(c: str) -> str:
    return str(c).strip().lower().replace(" ", "_").replace("-", "_")


def _find(cols, candidates):
    lookup = {_norm(c): c for c in cols}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def detect_columns(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
    label = _find(df.columns, LABEL_CANDIDATES)
    if label is None:
        raise ValueError(f"Could not find a sepsis label column. Columns are: {list(df.columns)}")
    return label, _find([c for c in df.columns if c != label], ID_CANDIDATES)


def _to_binary(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s):
        return (pd.to_numeric(s, errors="coerce").fillna(0) > 0).astype(np.int8).to_numpy()
    return s.astype(str).str.strip().str.lower().isin(
        ["1", "yes", "true", "sepsis", "positive", "y", "t"]).astype(np.int8).to_numpy()


HISTORY_VITALS = PHYSIO_DISPLAY          # vitals that get 6-hour trend features


def add_history_features(raw: pd.DataFrame, filled: pd.DataFrame, ids: np.ndarray, hours: int = 6) -> pd.DataFrame:
    """Causal per-patient history features (they only look at the patient's own PAST rows).

    <vital>_d<h> : current value minus the value h hours ago           (trend)
    <vital>_m<h> : mean of the last h hours                            (smoothed level)
    n_labs_cum   : lab values measured so far in this stay             (clinicians order labs when worried)
    hrs_since_lab: hours since any lab was last measured               (age of the newest lab information)

    `raw` is the table before forward-fill (to see which labs were really measured), `filled` after it.
    Rows must be grouped by patient and in time order, as the PSV files are.
    """
    h = int(hours)
    key = pd.Series(ids, index=filled.index)
    out = {}
    vitals = [c for c in HISTORY_VITALS if c in filled.columns]
    if vitals:
        V = filled[vitals].astype(np.float32)
        g = V.groupby(key, sort=False)
        lag = g.shift(h)
        valid = V.notna().astype(np.float32)
        csum = V.fillna(0.0).groupby(key, sort=False).cumsum()
        ccnt = valid.groupby(key, sort=False).cumsum()
        csum_l = csum.groupby(key, sort=False).shift(h).fillna(0.0)
        ccnt_l = ccnt.groupby(key, sort=False).shift(h).fillna(0.0)
        mean_h = (csum - csum_l) / (ccnt - ccnt_l).replace(0.0, np.nan)
        for c in vitals:
            out[f"{c}_d{h}"] = (V[c] - lag[c]).astype(np.float32)
            out[f"{c}_m{h}"] = mean_h[c].astype(np.float32)
    labs = [c for c in PHYSIO_LABS if c in raw.columns]
    if labs:
        measured = raw[labs].notna().sum(axis=1)
        out["n_labs_cum"] = measured.groupby(key, sort=False).cumsum().astype(np.float32)
        pos = pd.Series(np.zeros(len(raw), dtype=np.float32), index=raw.index).groupby(key, sort=False).cumcount().astype(np.float32)
        last = pos.where(measured > 0).groupby(key, sort=False).ffill()
        out["hrs_since_lab"] = (pos - last).fillna(pos + 1.0).astype(np.float32)
    return pd.DataFrame(out, index=filled.index)


def build_feature_frame(df: pd.DataFrame, label_col: str, id_col: Optional[str],
                        history: bool = False, history_hours: int = 6):
    """Return numeric X, binary y and patient IDs; preserves original row order."""
    y = _to_binary(df[label_col])
    ids = df[id_col].astype(str).to_numpy() if id_col else None
    X = df.drop(columns=[label_col] + ([id_col] if id_col else [])).copy()
    X = X.loc[:, [c for c in X.columns if not str(c).lower().startswith("unnamed")]]
    for c in list(X.columns):
        if X[c].dtype == object or str(X[c].dtype).startswith("str"):
            if X[c].nunique(dropna=True) > 10:
                X = X.drop(columns=c)
    X = pd.get_dummies(X, dtype=np.float32)
    X = X.select_dtypes(include=[np.number]).astype(np.float32)
    X = X.loc[:, X.notna().any()]
    if ids is not None:
        raw = X
        X = X.groupby(pd.Series(ids, index=X.index), sort=False).ffill()
        if history:
            X = pd.concat([X, add_history_features(raw, X, ids, history_hours)], axis=1)
    return X.reset_index(drop=True), y, ids


def _rows_in_groups(codes: np.ndarray, group_codes: np.ndarray, n_codes: int) -> np.ndarray:
    """Row positions whose integer patient code is in group_codes.

    Uses a boolean lookup table, so it is O(rows). The old np.isin() on text patient IDs
    sorted ~1.5M Python strings and took many minutes on the full PhysioNet data.
    """
    member = np.zeros(int(n_codes), dtype=bool)
    member[np.asarray(group_codes, dtype=np.int64)] = True
    return np.flatnonzero(member[codes])


def split_indices(n, ids, train_frac, val_frac, seed):
    rng = np.random.default_rng(seed)
    if ids is not None:
        codes, uniques = pd.factorize(np.asarray(ids), sort=False)
        order = np.argsort(uniques.astype(str), kind="stable")      # same sorted order np.unique used -> same split as before
        uniq = order.copy()                                         # patient codes in sorted-ID order
        rng.shuffle(uniq)
        a, b = int(len(uniq) * train_frac), int(len(uniq) * (train_frac + val_frac))
        groups = {"tr": uniq[:a], "va": uniq[a:b], "st": uniq[b:]}
        return tuple(_rows_in_groups(codes, groups[k], len(uniques)) for k in ("tr", "va", "st"))
    idx = rng.permutation(n)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return idx[:a], idx[a:b], idx[b:]


def split_by_set(ids, sets, train_frac, val_frac, seed):
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    codes, uniques = pd.factorize(ids, sort=False)
    a_codes = np.unique(codes[sets == "A"])                         # patient codes that belong to set A
    a_codes = a_codes[np.argsort(uniques[a_codes].astype(str), kind="stable")]   # sorted by ID text, as before
    rng.shuffle(a_codes)
    i, j = int(len(a_codes) * train_frac), int(len(a_codes) * (train_frac + val_frac))
    pick = lambda group: _rows_in_groups(codes, group, len(uniques))
    return pick(a_codes[:i]), pick(a_codes[i:j]), pick(a_codes[j:]), np.flatnonzero(sets == "B")


def stream_order(idx, ids, rng, mode="patient"):
    idx = np.sort(np.asarray(idx, dtype=np.int64))
    if mode != "patient" or ids is None or len(idx) == 0:
        return rng.permutation(idx)
    sub = ids[idx]
    groups = pd.Series(idx).groupby(sub, sort=False)
    arrays = [g.to_numpy() for _, g in groups]
    order = rng.permutation(len(arrays))
    return np.concatenate([arrays[k] for k in order]) if arrays else idx


def inject_drift(X, coef, feat_std, continuous: List[str], start, magnitude, n_features, mode, ramp=0, active=None):
    """`active`: optional boolean mask (one entry per row) that switches the shift on and off, for recurring drift."""
    cols = coef[continuous].abs().sort_values(ascending=False).head(n_features).index.tolist()
    if not cols:
        return X.copy(), []
    sign = -1.0 if mode == "under_detect" else 1.0
    shift = sign * np.sign(coef[cols].values) * magnitude * feat_std[cols].values
    n = len(X)
    pos = np.arange(n)
    w = (pos >= start).astype(np.float32) if ramp <= 0 else np.clip((pos - start) / ramp, 0, 1)
    if active is not None:
        w = np.asarray(active, dtype=np.float32)
    out = X.copy()
    shifted = out[cols].to_numpy(dtype=np.float32) + w[:, None].astype(np.float32) * shift[None, :].astype(np.float32)
    for j, col in enumerate(cols):
        out[col] = shifted[:, j].astype(np.float32)
    return out, cols


class PatientPool:
    """Hands out WHOLE patients, in random order, so every patient in the stream has a complete time series.

    take(n_rows) adds patients until at least n_rows rows are covered (None = all remaining patients).
    mode "patient": each patient's hours stay together and in time order.
    mode "shuffle": the rows that were taken are shuffled (independent samples for the drift detector) -
                    patients are still complete, they are just interleaved.
    """

    def __init__(self, idx, ids: Optional[np.ndarray], rng):
        self.rng = rng
        idx = np.sort(np.asarray(idx))
        self.total = len(idx)
        self.pos = 0
        if ids is None or len(idx) == 0:
            self.groups = None
            self.rows = rng.permutation(idx)
            return
        codes = pd.factorize(ids[idx])[0]
        order = np.argsort(codes, kind="stable")          # idx is ascending, so time order is kept inside a patient
        sorted_idx = idx[order]
        bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
        perm = rng.permutation(len(bounds) - 1)
        self.groups = [sorted_idx[bounds[k]:bounds[k + 1]] for k in perm]

    def take(self, n_rows: Optional[int], mode: str = "shuffle") -> np.ndarray:
        if self.groups is None:
            stop = len(self.rows) if n_rows is None else self.pos + int(n_rows)
            out = self.rows[self.pos:stop]
            self.pos = min(stop, len(self.rows))
            return out
        taken, total = [], 0
        while self.pos < len(self.groups) and (n_rows is None or total < n_rows):
            g = self.groups[self.pos]
            taken.append(g)
            total += len(g)
            self.pos += 1
        out = np.concatenate(taken) if taken else np.empty(0, dtype=np.int64)
        return out if mode == "patient" else self.rng.permutation(out)
