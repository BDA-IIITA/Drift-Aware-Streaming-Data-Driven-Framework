"""Cost-sensitive threshold search with an exact sorted-score implementation."""
import numpy as np

GRID = np.round(np.linspace(0.01, 0.99, 99), 2)


def cost_curve(scores, labels, c_fp, c_fn, grid=GRID):
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.size != labels.size:
        raise ValueError("scores and labels must have equal lengths")
    if scores.size == 0:
        return np.zeros(len(grid), dtype=np.float64)
    neg = np.sort(scores[~labels])
    pos = np.sort(scores[labels])
    thresholds = np.asarray(grid, dtype=np.float64)
    fp = neg.size - np.searchsorted(neg, thresholds, side="left")
    fn = np.searchsorted(pos, thresholds, side="left")
    return c_fp * fp + c_fn * fn


def optimize_threshold(scores, labels, c_fp, c_fn, current, min_positives=3, grid=GRID):
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.size != labels.size:
        raise ValueError("scores and labels must have equal lengths")
    if scores.size == 0 or int(labels.sum()) < int(min_positives):
        return float(current), False, np.nan, np.nan
    costs = cost_curve(scores, labels, c_fp, c_fn, grid)
    best = float(costs.min())
    plateau = np.asarray(grid)[np.isclose(costs, best)]
    new_t = float(plateau[len(plateau) // 2])
    old_cost = float(cost_curve(scores, labels, c_fp, c_fn, np.array([current]))[0])
    return new_t, True, best, old_cost


# =============================================================================================
# Cold / warm search and alarm-budget objective
# =============================================================================================
from dataclasses import dataclass


@dataclass
class SearchResult:
    threshold: float        # chosen threshold (== current when ok is False)
    ok: bool                # False -> too few sepsis cases to optimise
    n_evals: int            # candidate thresholds evaluated by THIS search (the convergence measure)
    objective: float        # objective value at the chosen threshold (lower is better)
    objective_current: float  # objective value at the threshold that was in use
    full_best: float        # best objective over the whole grid (diagnostic only, not counted in n_evals)
    mode: str               # "cold" (full grid) or "warm" (local search around a starting threshold)

    @property
    def gap(self) -> float:
        """How far the chosen threshold is from the exhaustive optimum (0 = identical objective)."""
        return float(self.objective - self.full_best) if self.ok else float("nan")


class _Objective:
    """Objective over candidate thresholds for one window of (score, label) pairs.

    "cost"        : C_FP*FP + C_FN*FN
    "alarm_budget": missed sepsis rows (FN), but any threshold whose alert rate exceeds the budget
                    (alerts per 100 patient-hours, one row = one patient-hour) is ranked behind every
                    threshold that respects it.
    """

    def __init__(self, scores, labels, objective, c_fp, c_fn, budget_per_100h):
        self.neg = np.sort(scores[~labels])
        self.pos = np.sort(scores[labels])
        self.n = scores.size
        self.objective, self.c_fp, self.c_fn, self.budget = objective, float(c_fp), float(c_fn), float(budget_per_100h)

    def __call__(self, grid):
        grid = np.asarray(grid, dtype=np.float64)
        fp = self.neg.size - np.searchsorted(self.neg, grid, side="left")
        fn = np.searchsorted(self.pos, grid, side="left")
        if self.objective == "alarm_budget":
            alerts_per_100h = 100.0 * (fp + (self.pos.size - fn)) / max(self.n, 1)
            over = np.maximum(0.0, alerts_per_100h - self.budget)
            # infeasible thresholds rank by how far over budget they are (monotone in t), after all feasible ones
            return np.where(over > 0, self.pos.size + 1 + over, fn)
        return self.c_fp * fp + self.c_fn * fn


def _plateau_pick(grid, values):
    best = float(values.min())
    plateau = np.flatnonzero(np.isclose(values, best))
    return best, plateau


def _full_search(obj, grid):
    values = obj(grid)
    best, plateau = _plateau_pick(grid, values)
    return float(np.asarray(grid)[plateau[len(plateau) // 2]]), best, len(grid)


def _warm_search(obj, grid, start, radius, grow=2.0):
    """Expanding local search: evaluate a small window around `start`; if the best value sits on the
    window edge, widen on that side and repeat. Stops as soon as the optimum is strictly inside the
    evaluated window (or the window covers the whole grid)."""
    grid = np.asarray(grid, dtype=np.float64)
    G = len(grid)
    step = float(np.median(np.diff(grid))) if G > 1 else 1.0
    r = max(1, int(round(radius / step)))
    s = int(np.argmin(np.abs(grid - start)))
    lo, hi = max(0, s - r), min(G - 1, s + r)
    seen = {}

    while True:
        todo = [i for i in range(lo, hi + 1) if i not in seen]
        if todo:
            vals = obj(grid[todo])
            seen.update({i: float(v) for i, v in zip(todo, vals)})
        window = np.array([seen[i] for i in range(lo, hi + 1)])
        best, plateau = _plateau_pick(grid[lo:hi + 1], window)
        plateau = plateau + lo
        hit_left = plateau[0] == lo and lo > 0
        hit_right = plateau[-1] == hi and hi < G - 1
        if not (hit_left or hit_right):
            break
        r = max(r + 1, int(round(r * grow)))
        if hit_left:
            lo = max(0, lo - r)
        if hit_right:
            hi = min(G - 1, hi + r)
    return float(grid[plateau[len(plateau) // 2]]), best, len(seen)


def find_threshold(scores, labels, cfg, current, min_positives=None, warm_from=None, grid=GRID) -> SearchResult:
    """Pick a threshold for the objective in `cfg` (cost or alarm budget).

    warm_from=None  -> COLD start: exhaustive sweep of the whole grid (len(grid) evaluations).
    warm_from=x     -> WARM start: local expanding search around x (usually a fraction of the evaluations).
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.size != labels.size:
        raise ValueError("scores and labels must have equal lengths")
    need = cfg.min_positives if min_positives is None else min_positives
    mode = "cold" if warm_from is None else "warm"
    if scores.size == 0 or int(labels.sum()) < int(need):
        return SearchResult(float(current), False, 0, float("nan"), float("nan"), float("nan"), mode)

    obj = _Objective(scores, labels, getattr(cfg, "objective", "cost"), cfg.cost_fp, cfg.cost_fn,
                     getattr(cfg, "alarm_budget_per_100h", 10.0))
    full_t, full_best, full_n = _full_search(obj, grid)
    if warm_from is None:
        t, best, n_evals = full_t, full_best, full_n
    else:
        t, best, n_evals = _warm_search(obj, grid, float(warm_from), getattr(cfg, "warm_radius", 0.08))
    cur = float(obj(np.array([current]))[0])
    # full_best above is a diagnostic for the optimality gap; only `n_evals` counts as search effort.
    return SearchResult(t, True, int(n_evals), float(best), cur, float(full_best), mode)
