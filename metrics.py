"""Evaluation helpers: confusion counts, precision/recall/F1, total cost, rolling and phase-wise comparison."""
import numpy as np
import pandas as pd


def summarize(y, pred, c_fp, c_fn):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = max(len(y), 1)
    return {"Precision": round(prec, 3), "Recall": round(rec, 3), "F1": round(f1, 3),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "Alerts": tp + fp,
            "Alerts/100h": round(100.0 * (tp + fp) / n, 2),                    # alarm-fatigue rate (1 row = 1 patient-hour)
            "False-alarm rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "Missed-sepsis rate": round(fn / (tp + fn), 3) if tp + fn else 0.0,
            "Total cost": float(c_fp * fp + c_fn * fn)}


def compare(df, cfg, start=None, end=None):
    """Fixed vs Adaptive table on df[start:end]."""
    d = df.iloc[start:end]
    rows = {"Fixed threshold": summarize(d.label, d.alert_fixed, cfg.cost_fp, cfg.cost_fn),
            "Adaptive threshold": summarize(d.label, d.alert_adaptive, cfg.cost_fp, cfg.cost_fn)}
    return pd.DataFrame(rows).T


def add_cost_columns(df, cfg):
    """Per-step cost for both policies + cumulative sums (used for plots)."""
    y = df.label.astype(bool)
    for k in ("fixed", "adaptive"):
        a = df[f"alert_{k}"].astype(bool)
        df[f"cost_{k}"] = np.where(a & ~y, cfg.cost_fp, np.where(~a & y, cfg.cost_fn, 0.0))
        df[f"cum_cost_{k}"] = df[f"cost_{k}"].cumsum()
    return df


def rolling_recall_precision(df, window=300):
    out = pd.DataFrame(index=df.index)
    y = df.label.astype(bool)
    for k in ("fixed", "adaptive"):
        a = df[f"alert_{k}"].astype(bool)
        tp = (a & y).astype(int).rolling(window, min_periods=window // 4).sum()
        fn = (~a & y).astype(int).rolling(window, min_periods=window // 4).sum()
        fp = (a & ~y).astype(int).rolling(window, min_periods=window // 4).sum()
        out[f"recall_{k}"] = tp / (tp + fn).replace(0, np.nan)
        out[f"precision_{k}"] = tp / (tp + fp).replace(0, np.nan)
    return out


# --------------------------------------------------------------------------- patient-level view
def patient_level(df, ordered=True):
    """Patient-level view of the same alerts.

    Caught            : a sepsis patient with at least one alert on a sepsis-labelled hour.
    Alert delay (h)   : first alert on a sepsis-labelled hour minus the first sepsis-labelled hour (needs time-ordered
                        rows, i.e. stream_order="patient"; otherwise NaN). PhysioNet labels start 6 h before onset.
    False-alarm pts   : share of non-sepsis patients who received at least one alert.
    """
    p = df["patient"].to_numpy()
    y = df["label"].to_numpy().astype(bool)
    t = pd.Series(np.arange(len(df))).groupby(p, sort=False).cumcount().to_numpy()
    rows = {}
    for name, key in (("Fixed threshold", "fixed"), ("Adaptive threshold", "adaptive")):
        a = df[f"alert_{key}"].to_numpy().astype(bool)
        tmp = pd.DataFrame({"p": p, "y": y, "a": a, "t": t})
        g = tmp.groupby("p", sort=False)
        sepsis = g["y"].any()
        caught = tmp.assign(c=tmp.y & tmp.a).groupby("p", sort=False)["c"].any()
        any_alert = g["a"].any()
        n_sep, n_non = int(sepsis.sum()), int((~sepsis).sum())
        delay = np.nan
        if ordered and n_sep:
            first_pos = tmp[tmp.y].groupby("p", sort=False)["t"].min()
            first_hit = tmp[tmp.y & tmp.a].groupby("p", sort=False)["t"].min()
            d = (first_hit - first_pos.reindex(first_hit.index)).dropna()
            delay = float(d.median()) if len(d) else np.nan
        rows[name] = {"Sepsis patients": n_sep,
                      "Caught": int(caught[sepsis].sum()) if n_sep else 0,
                      "Patient sensitivity": round(float(caught[sepsis].mean()), 3) if n_sep else np.nan,
                      "Median alert delay (h)": round(delay, 1) if delay == delay else np.nan,
                      "Non-sepsis patients alerted": int(any_alert[~sepsis].sum()) if n_non else 0,
                      "False-alarm patients": round(float(any_alert[~sepsis].mean()), 3) if n_non else np.nan}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- warm vs cold convergence
def adaptation_summary(df, events, cfg, horizon=None):
    """One row per drift episode: how the adaptive threshold reacted and how quickly it settled.

    Steps to converge : steps from detection until the threshold is within cfg.convergence_tol of the value it
                        finally settles on in that episode (0 = right at detection, e.g. restored from memory).
    Search evals      : candidate thresholds evaluated in the episode (a cold full-grid search costs len(grid)).
    Cost first N steps: adaptive vs fixed cost in the N steps after detection (N = optimiser window by default).
    """
    horizon = int(horizon or cfg.opt_window)
    eps = {}
    for e in events:
        k = e.get("episode")
        if k is not None:
            eps.setdefault(k, []).append(e)
    rows = []
    for k in sorted(eps):
        ev = eps[k]
        drift = next((e for e in ev if e["type"] == "drift"), None)
        if drift is None:
            continue
        d = drift["step"]
        moves = [e for e in ev if e["type"] in ("warm_start", "threshold") and "new" in e]
        searches = [e for e in ev if e["type"] == "search"]
        hit = next((e for e in ev if e["type"] == "warm_start"), None)
        lag = np.nan
        if moves:
            final = moves[-1]["new"]
            lag = next(e["step"] for e in moves if abs(e["new"] - final) <= cfg.convergence_tol) - d
        win = df.iloc[d:d + horizon]
        rows.append({"Episode": k, "Drift step": d,
                     "Start": f"memory (regime #{hit['regime']})" if hit else ("warm (previous threshold)" if cfg.warm_start else "cold"),
                     "Threshold before": round(moves[0]["old"], 2) if moves else np.nan,
                     "Threshold after": round(moves[-1]["new"], 2) if moves else np.nan,
                     "Steps to converge": lag,
                     "Search evals": int(sum(e.get("n_evals", 0) for e in searches)),
                     "Adaptive cost (first N)": float(win["cost_adaptive"].sum()),
                     "Fixed cost (first N)": float(win["cost_fixed"].sum()),
                     "Top shifted features": describe_explain(drift.get("explain") or [])})
    return pd.DataFrame(rows)


def describe_explain(explain, k=3):
    return ", ".join(f"{e['feature']} {e['shift_sd']:+.1f}" for e in explain[:k])


# --------------------------------------------------------------------------- PhysioNet/CinC 2019 utility
def _patient_utility(labels, preds, dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1.0, min_u_fn=-2.0, u_fp=-0.05, u_tn=0.0):
    """Time-aware utility of one patient's hourly alerts (re-implementation of the challenge's definition)."""
    n = len(labels)
    septic = bool(np.any(labels))
    pred = np.asarray(preds, dtype=bool)
    u = np.zeros(n)
    if not septic:
        u[pred] = u_fp
        u[~pred] = u_tn
        return float(u.sum())
    t_sepsis = int(np.argmax(labels)) - dt_optimal          # labels start 6 h before onset
    m1 = max_u_tp / (dt_optimal - dt_early); b1 = -m1 * dt_early
    m2 = -max_u_tp / (dt_late - dt_optimal); b2 = -m2 * dt_late
    m3 = min_u_fn / (dt_late - dt_optimal); b3 = -m3 * dt_optimal
    rel = np.arange(n, dtype=float) - t_sepsis
    active = rel < dt_late                                   # nothing counts from t_sepsis + dt_late on
    early = pred & active & (rel <= dt_optimal)
    u[early] = np.maximum(m1 * rel[early] + b1, u_fp)
    late = pred & active & (rel > dt_optimal)
    u[late] = m2 * rel[late] + b2
    missed = ~pred & active & (rel >= dt_optimal)
    u[missed] = m3 * rel[missed] + b3
    return float(u.sum())


def _best_predictions(labels, dt_early=-12, dt_optimal=-6, dt_late=3):
    n = len(labels)
    best = np.zeros(n, dtype=bool)
    if np.any(labels):
        t_sepsis = int(np.argmax(labels)) - dt_optimal
        best[max(0, t_sepsis + dt_early):min(t_sepsis + dt_late + 1, n)] = True
    return best


def utility_table(df):
    """Normalised PhysioNet/CinC 2019 utility for both policies (1 = optimal timing, 0 = never alert, <0 = worse).

    Needs complete patient timelines, so only patients whose every hour (ICULOS 1..n) is in the stream are scored.
    Re-implemented from the challenge definition: check it against the official evaluate_sepsis_score.py
    before quoting the numbers as challenge scores.
    """
    names = ("Fixed threshold", "Adaptive threshold")
    if "iculos" not in df.columns:
        return pd.DataFrame({"Normalized utility": {n: np.nan for n in names}})
    p = pd.factorize(df["patient"].to_numpy())[0]
    hour = df["iculos"].to_numpy().astype(int)
    order = np.lexsort((hour, p))
    p, hour = p[order], hour[order]
    y = df["label"].to_numpy().astype(bool)[order]
    counts = np.bincount(p)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    complete = [k for k in range(len(counts)) if hour[bounds[k]] == 1 and hour[bounds[k + 1] - 1] == counts[k]
                and counts[k] == len(np.unique(hour[bounds[k]:bounds[k + 1]]))]
    best_total = none_total = 0.0
    for k in complete:
        lab = y[bounds[k]:bounds[k + 1]]
        best_total += _patient_utility(lab, _best_predictions(lab))
        none_total += _patient_utility(lab, np.zeros(len(lab), dtype=bool))
    n_sepsis = int(sum(y[bounds[k]:bounds[k + 1]].any() for k in complete))
    rows = {}
    for name, key in zip(names, ("fixed", "adaptive")):
        a = df[f"alert_{key}"].to_numpy().astype(bool)[order]
        total = sum(_patient_utility(y[bounds[k]:bounds[k + 1]], a[bounds[k]:bounds[k + 1]]) for k in complete)
        denom = best_total - none_total
        rows[name] = {"Normalized utility": round((total - none_total) / denom, 4) if denom > 0 else np.nan,
                      "Complete patients scored": len(complete), "Sepsis patients scored": n_sepsis,
                      "Patients in stream": int(len(counts))}
    return pd.DataFrame(rows).T
