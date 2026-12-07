"""Drift memory bank: remembers past operating regimes and the alert threshold that worked in each.

A *regime* is described by a tiny label-free signature of the risk-score stream, measured against the
very first reference window of the run:

    signature = [ (mean log-odds - ref mean) / ref SD ,  (SD of log-odds / ref SD) - 1 ]

When the drift detector fires, the engine looks up the nearest stored regime. If it is close enough, the
stored threshold is restored immediately (a WARM START that needs no new labels); otherwise the search
starts from the threshold currently in use. Once a threshold has been confirmed on labelled data, it is
written back so the next visit to the same regime starts from it.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def make_signature(scores, mu0: float, sd0: float) -> np.ndarray:
    z = logit(scores)
    return np.array([(float(z.mean()) - mu0) / sd0, float(z.std()) / sd0 - 1.0])


@dataclass
class Regime:
    id: int
    signature: np.ndarray
    threshold: float
    created_step: int
    updated_step: int
    hits: int = 0          # how many times it was recognised and reused


@dataclass
class DriftMemory:
    match_dist: float = 0.5              # reuse a stored threshold when the nearest regime is this close
    max_regimes: int = 12
    regimes: List[Regime] = field(default_factory=list)

    @property
    def merge_dist(self) -> float:
        """Regimes closer than this are treated as the same one when storing (keeps B separate from A)."""
        return 0.5 * self.match_dist

    def __len__(self):
        return len(self.regimes)

    def nearest(self, signature) -> Tuple[Optional[Regime], float]:
        if not self.regimes:
            return None, float("inf")
        d = [float(np.linalg.norm(r.signature - signature)) for r in self.regimes]
        k = int(np.argmin(d))
        return self.regimes[k], d[k]

    def match(self, signature) -> Tuple[Optional[Regime], float]:
        """Nearest stored regime if it is within `match_dist`, else (None, distance)."""
        reg, dist = self.nearest(signature)
        return (reg, dist) if reg is not None and dist <= self.match_dist else (None, dist)

    def store(self, signature, threshold: float, step: int) -> Regime:
        """Add a regime, or refresh the one it matches (running average of the signature)."""
        reg, dist = self.nearest(signature)
        if reg is not None and dist <= self.merge_dist:
            reg.signature = 0.5 * (reg.signature + np.asarray(signature))
            reg.threshold, reg.updated_step = float(threshold), step
            return reg
        reg = Regime(len(self.regimes), np.asarray(signature, dtype=float), float(threshold), step, step)
        self.regimes.append(reg)
        if len(self.regimes) > self.max_regimes:      # drop the least reused, oldest regime
            drop = min(self.regimes, key=lambda r: (r.hits, r.updated_step))
            if drop is not reg:
                self.regimes.remove(drop)
        return reg

    def table(self):
        return [{"Regime": r.id, "Threshold": round(r.threshold, 2), "Times reused": r.hits,
                 "Score shift (SD)": round(float(r.signature[0]), 2), "Spread change": round(float(r.signature[1]), 2),
                 "Created at step": r.created_step} for r in self.regimes]
