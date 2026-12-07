"""Streaming engine: replays the test stream one patient-row at a time and runs BOTH policies in lock-step.

  FIXED    : threshold chosen once on validation data, never changed.
  ADAPTIVE : same start threshold; on drift it re-optimises the threshold on recent labelled data
             (+ one refinement pass later). The model is NEVER retrained.

The adaptive policy has two modes (cfg.warm_start):
  COLD : every drift is a fresh problem - exhaustive threshold search over the whole grid.
  WARM : reuse past knowledge. A drift-memory bank stores each regime's confirmed threshold; when the same
         regime comes back (recognised memory_sig_window rows after the detection, from the score pattern
         alone) the stored threshold is restored with no new labels, and searches only explore a small
         window around the current threshold.

What the threshold optimises is set by cfg.objective ("cost" or "alarm_budget"). Each drift event also
carries an explanation of which measurements shifted.
"""
from collections import deque
import numpy as np

from drift_detector import DriftDetector
from drift_explainer import describe, explain_shift
from drift_memory import DriftMemory, logit, make_signature
from threshold_optimizer import find_threshold


class StreamEngine:
    def __init__(self, scores, labels, patients, cfg, t0, drift_start=None, features=None, feature_names=None):
        self.scores, self.labels, self.patients = np.asarray(scores), np.asarray(labels), np.asarray(patients)
        self.cfg, self.t0, self.drift_start = cfg, t0, drift_start
        self.features = None if features is None else np.asarray(features, dtype=np.float32)
        self.feature_names: list = list(feature_names) if feature_names is not None else []
        if self.features is not None and (len(self.features) != len(self.scores) or
                                          self.features.shape[1] != len(self.feature_names)):
            raise ValueError("features must have one row per stream step and one name per column")
        self.memory = DriftMemory(cfg.memory_match_dist)

    def __len__(self):
        return len(self.scores)

    def _explain(self, ref_start, i):
        """Which features moved between the detector's reference window and the window that triggered it."""
        if self.features is None:
            return []
        c = self.cfg
        ref = self.features[ref_start:ref_start + c.ref_size]
        rec = self.features[max(0, i - c.window + 1):i + 1]
        if len(ref) < 20 or len(rec) < 20:
            return []
        return explain_shift(ref, rec, self.feature_names, c.explain_top_k)

    def _design_effect(self, ref_start):
        """Variance inflation of a window mean caused by several rows per patient: 1 + (m - 1) * ICC.

        ICC is the share of log-odds variance that sits between patients (one-way ANOVA estimate on the
        reference window); m is how many rows of one patient a detector window holds on average. Shuffled
        streams give m ~ 1 -> deff 1; patient-after-patient streams give a large deff."""
        c = self.cfg
        ids = self.patients[ref_start:ref_start + c.ref_size]
        z = logit(self.scores[ref_start:ref_start + c.ref_size])
        n = len(z)
        if n < 30:
            return 1.0
        codes = np.unique(ids, return_inverse=True)[1]
        k = int(codes.max()) + 1
        if k < 2 or k >= n:
            return 1.0
        counts = np.bincount(codes, minlength=k).astype(float)
        means = np.bincount(codes, weights=z, minlength=k) / counts
        grand = z.mean()
        msb = float((counts * (means - grand) ** 2).sum() / (k - 1))
        msw = float(((z - means[codes]) ** 2).sum() / max(n - k, 1))
        n0 = (n - float((counts ** 2).sum()) / n) / (k - 1)
        icc = max(0.0, (msb - msw) / max(msb + (n0 - 1.0) * msw, 1e-12))
        in_window = len(set(ids[:c.window]))
        m = c.window / max(in_window, 1)
        return float(max(1.0, 1.0 + (m - 1.0) * icc))

    def stream(self):
        c = self.cfg
        thr_a, thr_f = self.t0, self.t0
        det = DriftDetector(c.window, c.ref_size, c.z_thresh, c.min_shift_sd, c.cooldown)
        keep = max(c.window, c.opt_window, c.memory_sig_window)
        buf_s, buf_y = deque(maxlen=keep), deque(maxlen=keep)
        refine_at, last_voice, spoken = None, -10 ** 9, set()
        ref_start, ref0, episode, armed, lookup_at = 0, None, 0, False, None

        def signature():
            assert ref0 is not None
            return make_signature(np.array(list(buf_s)[-c.memory_sig_window:]), ref0[0], ref0[1])

        for i in range(len(self.scores)):
            s, y = float(self.scores[i]), int(self.labels[i])
            alert_a, alert_f = s >= thr_a, s >= thr_f
            events = []

            if alert_a and i - last_voice >= c.high_risk_voice_gap and self.patients[i] not in spoken:
                last_voice = i
                spoken.add(self.patients[i])
                events.append({"step": i, "type": "high_risk", "voice": "High sepsis risk detected",
                               "message": f"High sepsis risk detected - patient {self.patients[i]} (risk {s:.2f})"})

            buf_s.append(s); buf_y.append(y)
            cost_a = c.cost_fp if (alert_a and y == 0) else (c.cost_fn if (not alert_a and y == 1) else 0.0)
            drift, info = det.update(s, cost_a)
            thr_used = thr_a

            if det.ready and not armed:                          # a new reference window just completed
                armed = True
                det.deff = self._design_effect(ref_start) if c.cluster_correction else 1.0
            if ref0 is None and det.ready:                       # first regime is now known: remember it
                ref0 = (det.mu_s, det.sd_s)
                if c.warm_start:
                    self.memory.store(np.zeros(2), self.t0, i)

            if drift:
                episode += 1
                expl = self._explain(ref_start, i)
                why = f" - shifted: {describe(expl)}" if expl else ""
                events.append({"step": i, "type": "drift", "voice": "Drift detected, optimizing threshold",
                               "episode": episode, "explain": expl,
                               "message": f"Drift detected ({info['reason']}; z={max(abs(info['z_score']), info['z_cost']):.1f})"
                                          f"{why} - optimizing threshold"})
                start_from = thr_a if (c.warm_start and ref0 is not None) else None   # warm search starts from what we know
                # Recognising the regime needs a signature of post-drift rows only, so the memory lookup waits
                # until memory_sig_window rows have arrived after the detection.
                lookup_at = i + c.memory_sig_window if start_from is not None else None
                res = find_threshold(list(buf_s)[-c.window:], list(buf_y)[-c.window:], c, thr_a,
                                     c.min_positives, warm_from=start_from)
                events.append({"step": i, "type": "search", "voice": None, "episode": episode, "phase": "detect",
                               "mode": res.mode, "n_evals": res.n_evals, "gap": res.gap,
                               "message": f"{res.mode} search: {res.n_evals} candidate thresholds evaluated"})
                if res.ok:
                    events.append({"step": i, "type": "threshold", "voice": "Threshold updated", "episode": episode,
                                   "phase": "detect", "mode": res.mode, "n_evals": res.n_evals,
                                   "message": f"Threshold updated {thr_a:.2f} -> {res.threshold:.2f}",
                                   "old": thr_a, "new": res.threshold})
                    thr_a = res.threshold
                else:
                    events.append({"step": i, "type": "info", "voice": None, "episode": episode,
                                   "message": "Too few sepsis cases in window - threshold unchanged"})
                refine_at = i + c.refine_after
                det.reset(); ref_start = i + 1; armed = False
            elif refine_at is not None and i >= refine_at:
                refine_at = None
                res = find_threshold(list(buf_s)[-c.opt_window:], list(buf_y)[-c.opt_window:], c, thr_a,
                                     c.min_positives, warm_from=thr_a if c.warm_start else None)
                events.append({"step": i, "type": "search", "voice": None, "episode": episode, "phase": "refine",
                               "mode": res.mode, "n_evals": res.n_evals, "gap": res.gap,
                               "message": f"{res.mode} search: {res.n_evals} candidate thresholds evaluated"})
                if res.ok and abs(res.threshold - thr_a) > 1e-9:
                    events.append({"step": i, "type": "threshold", "voice": "Threshold updated", "episode": episode,
                                   "phase": "refine", "mode": res.mode, "n_evals": res.n_evals,
                                   "message": f"Threshold refined {thr_a:.2f} -> {res.threshold:.2f} (post-drift data)",
                                   "old": thr_a, "new": res.threshold})
                    thr_a = res.threshold
                if c.warm_start and ref0 is not None and res.ok:  # confirmed on labelled data: remember it
                    self.memory.store(signature(), thr_a, i)
                det.reset(); ref_start = i + 1; armed = False

            if lookup_at is not None and i >= lookup_at and not drift:
                lookup_at = None
                reg, dist = self.memory.match(signature())
                if reg is not None:                              # known regime: restore its threshold, no labels needed
                    reg.hits += 1
                    events.append({"step": i, "type": "warm_start", "voice": "Known pattern recognised, threshold restored",
                                   "episode": episode, "mode": "warm", "phase": "memory", "n_evals": 0,
                                   "old": thr_a, "new": reg.threshold, "regime": reg.id, "distance": dist,
                                   "message": f"Known regime #{reg.id} recognised (distance {dist:.2f}) - "
                                              f"threshold {thr_a:.2f} -> {reg.threshold:.2f} restored from memory"})
                    thr_a = reg.threshold

            yield {"step": i, "patient": self.patients[i], "score": s, "label": y,
                   "thr_adaptive": thr_used, "thr_fixed": thr_f,
                   "alert_adaptive": bool(alert_a), "alert_fixed": bool(alert_f),
                   "state": info["state"], "z_score": info["z_score"], "events": events}
