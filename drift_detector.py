"""Custom rolling statistical drift detector (not the ADWIN algorithm).

Signals: label-free log-odds score shift and label-aware prediction-cost increase.
The latter assumes labels are available to the simulator at prediction time.
"""
from collections import deque
import numpy as np


class DriftDetector:
    deff: float = 1.0      # design effect for patient-clustered rows (1 = independent rows); set by the engine
    def __init__(self, window=200, ref_size=500, z_thresh=5.0,
                 min_shift_sd=0.3, cooldown=300):
        self.window = max(2, int(window))
        self.ref_size = max(2, int(ref_size))
        self.z_thresh = float(z_thresh)
        self.min_shift_sd = float(min_shift_sd)
        self.cooldown = max(0, int(cooldown))
        self.reset()

    def reset(self):
        self.ref_s, self.ref_c = [], []
        self.ready = False
        self.win_s, self.win_c = deque(), deque()
        self.sum_s = self.sum_c = 0.0
        self.cool = self.cooldown

    def update(self, score: float, cost: float):
        if self.cool > 0:
            self.cool -= 1
        p = float(np.clip(score, 1e-4, 1 - 1e-4))
        logit = float(np.log(p / (1 - p)))
        cost = float(cost)

        if not self.ready:
            self.ref_s.append(logit)
            self.ref_c.append(cost)
            if len(self.ref_s) >= self.ref_size:
                rs = np.asarray(self.ref_s, dtype=np.float64)
                rc = np.asarray(self.ref_c, dtype=np.float64)
                self.mu_s = float(rs.mean())
                self.sd_s = max(float(rs.std()), 1e-3)
                self.mu_c = float(rc.mean())
                self.sd_c = max(float(rc.std()), 1e-3)
                self.ref_s = self.ref_c = None
                self.ready = True
            return False, {"state": "WARMUP", "z_score": 0.0, "z_cost": 0.0, "shift_sd": 0.0}

        self.win_s.append(logit)
        self.win_c.append(cost)
        self.sum_s += logit
        self.sum_c += cost
        if len(self.win_s) > self.window:
            self.sum_s -= self.win_s.popleft()
            self.sum_c -= self.win_c.popleft()
        if len(self.win_s) < self.window:
            return False, {"state": "STABLE", "z_score": 0.0, "z_cost": 0.0, "shift_sd": 0.0}

        m_s = self.sum_s / self.window
        m_c = self.sum_c / self.window
        root_w = 1.0 / np.sqrt(1.0 / self.window + 1.0 / self.ref_size)
        # rows of one patient are correlated, so a window holds fewer independent samples than rows:
        # inflate the standard error by sqrt(deff) (deff = 1 for independent rows)
        inflate = float(np.sqrt(max(self.deff, 1.0)))
        z_s = (m_s - self.mu_s) / (self.sd_s / root_w) / inflate
        z_c = (m_c - self.mu_c) / (self.sd_c / root_w) / inflate
        shift_sd = abs(m_s - self.mu_s) / self.sd_s
        score_drift = abs(z_s) > self.z_thresh and shift_sd > self.min_shift_sd
        cost_drift = z_c > self.z_thresh and m_c > 1.5 * max(self.mu_c, 1e-6)
        drift = (score_drift or cost_drift) and self.cool == 0
        return drift, {"state": "DRIFT" if drift else "STABLE",
                       "z_score": float(z_s), "z_cost": float(z_c),
                       "shift_sd": float(shift_sd),
                       "reason": "score shift" if score_drift else ("cost rise" if cost_drift else "")}
