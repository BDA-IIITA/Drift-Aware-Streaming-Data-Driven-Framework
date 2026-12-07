"""Explainable drift: which measurements moved when the detector fired?

Compares the recent window against the detector's reference window, feature by feature, using a pooled
standardised mean difference (Cohen's d). Positive = the feature is now higher than in the reference.
"""
from typing import List, Sequence

import numpy as np


def explain_shift(reference: np.ndarray, recent: np.ndarray, names: Sequence[str], top_k: int = 5) -> List[dict]:
    reference = np.asarray(reference, dtype=np.float64)
    recent = np.asarray(recent, dtype=np.float64)
    if reference.size == 0 or recent.size == 0 or reference.shape[1] != recent.shape[1]:
        return []
    m_ref, m_rec = reference.mean(axis=0), recent.mean(axis=0)
    pooled = np.sqrt(0.5 * (reference.var(axis=0) + recent.var(axis=0)))
    ok = pooled > 1e-9
    d = np.zeros(len(m_ref))
    d[ok] = (m_rec[ok] - m_ref[ok]) / pooled[ok]
    order = np.argsort(-np.abs(d))[:top_k]
    return [{"feature": str(names[j]), "shift_sd": float(d[j]),
             "reference_mean": float(m_ref[j]), "recent_mean": float(m_rec[j])} for j in order if abs(d[j]) > 0]


def describe(explain: List[dict], k: int = 3) -> str:
    return ", ".join(f"{e['feature']} {e['shift_sd']:+.1f} SD" for e in explain[:k])
