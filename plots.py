"""Matplotlib figures shared by the Streamlit dashboard and the CLI."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from metrics import rolling_recall_precision

C_FIX, C_ADA, C_POS, C_NEG = "#d62728", "#1f77b4", "#e45756", "#9aa5b1"


def _drift_markers(ax, drift_start, events):
    """drift_start: one step, or a list of steps (recurring plan) where the true regime changes."""
    if drift_start is not None:
        pts = list(drift_start) if isinstance(drift_start, (list, tuple, np.ndarray)) else [drift_start]
        for k, x in enumerate(pts):
            ax.axvline(x, color="black", ls=":", lw=1.2, label="True regime change" if k == 0 else None)
    first = True
    for e in events:
        if e["type"] == "drift":
            ax.axvline(e["step"], color="orange", lw=1.2, label="Drift detected" if first else None)
            first = False
    first = True
    for e in events:
        if e["type"] == "warm_start":
            ax.axvline(e["step"], color="green", ls="--", lw=1.2, label="Warm start (memory)" if first else None)
            first = False


def fig_risk_stream(df, events, drift_start, last_n=500):
    d = df.iloc[-last_n:]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    neg, pos = d[d.label == 0], d[d.label == 1]
    ax.scatter(neg.step, neg.score, s=6, c=C_NEG, alpha=.5, label="No sepsis")
    ax.scatter(pos.step, pos.score, s=14, c=C_POS, label="Sepsis (true)")
    ax.step(d.step, d.thr_adaptive, where="post", c=C_ADA, lw=2, label="Adaptive threshold")
    ax.step(d.step, d.thr_fixed, where="post", c=C_FIX, lw=1.5, ls="--", label="Fixed threshold")
    _drift_markers(ax, drift_start, [e for e in events if e["step"] >= d.step.iloc[0]])
    ax.set(ylim=(0, 1.02), xlabel="Stream step", ylabel="Sepsis risk score", title="Risk score stream")
    ax.legend(loc="upper left", fontsize=7, ncol=3)
    fig.tight_layout()
    return fig


def fig_threshold_history(df, events, drift_start):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.step(df.step, df.thr_adaptive, where="post", c=C_ADA, lw=2, label="Adaptive")
    ax.step(df.step, df.thr_fixed, where="post", c=C_FIX, ls="--", label="Fixed")
    _drift_markers(ax, drift_start, events)
    ax.set(ylim=(0, 1), xlabel="Stream step", ylabel="Threshold", title="Threshold history")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_cumulative_cost(df, events, drift_start):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(df.step, df.cum_cost_fixed, c=C_FIX, label="Fixed")
    ax.plot(df.step, df.cum_cost_adaptive, c=C_ADA, label="Adaptive")
    _drift_markers(ax, drift_start, events)
    ax.set(xlabel="Stream step", ylabel="Cumulative cost", title="Cumulative cost (lower = better)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_rolling(df, events, drift_start, window=300):
    r = rolling_recall_precision(df, window)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, m in zip(axes, ("recall", "precision")):
        ax.plot(df.step, r[f"{m}_fixed"], c=C_FIX, label="Fixed")
        ax.plot(df.step, r[f"{m}_adaptive"], c=C_ADA, label="Adaptive")
        _drift_markers(ax, drift_start, events)
        ax.set(ylim=(0, 1.02), xlabel="Stream step", title=f"Rolling {m} (window {window})")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_bars(table, title="Fixed vs Adaptive"):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, col in zip(axes, ("Total cost", "FN", "FP")):
        vals = table[col].values
        bars = ax.bar(["Fixed", "Adaptive"], vals, color=[C_FIX, C_ADA])
        ax.bar_label(bars, fmt="%g")
        ax.set_title(col)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig_drift_features(explain, title="Why did drift fire? Features that shifted most"):
    """Horizontal bars of the standardised shift (recent window vs reference window) per feature."""
    fig, ax = plt.subplots(figsize=(5, 0.45 * max(len(explain), 2) + 1.2))
    if explain:
        names = [e["feature"] for e in explain][::-1]
        vals = [e["shift_sd"] for e in explain][::-1]
        bars = ax.barh(names, vals, color=[C_POS if v > 0 else C_ADA for v in vals])
        ax.bar_label(bars, fmt="%+.1f", fontsize=7, padding=2)
        ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Shift in standard deviations (+ = higher than reference)", title=title)
    fig.tight_layout()
    return fig


def fig_warm_cold(cold, warm):
    """Cold vs warm start: mean search evaluations and mean steps-to-converge per drift episode."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, col, title in zip(axes, ("Search evals", "Steps to converge"),
                              ("Candidate thresholds evaluated\n(per drift, lower = faster)",
                               "Steps until threshold settles\n(per drift, lower = faster)")):
        vals = [float(np.nanmean(cold[col])) if len(cold) else 0.0, float(np.nanmean(warm[col])) if len(warm) else 0.0]
        bars = ax.bar(["Cold restart", "Warm start"], vals, color=[C_FIX, C_ADA])
        ax.bar_label(bars, fmt="%.0f")
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig
