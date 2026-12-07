"""Generate a 10,000-row synthetic ICU dataset (development / prototyping).

Usage:  python generate_synthetic_data.py [out.csv] [n_rows]
"""
import sys
import numpy as np
import pandas as pd


def generate_synthetic_icu(n_rows: int = 10_000, n_patients: int = 500, seed: int = 7,
                           effect: float = 0.55) -> pd.DataFrame:
    """`effect` scales how strongly sepsis shifts the vitals/labs (lower = harder, more realistic overlap)."""
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n_rows / n_patients))
    pid = np.repeat(np.arange(1, n_patients + 1), per)[:n_rows]
    hour = np.concatenate([np.arange(1, per + 1)] * n_patients)[:n_rows]
    n = len(pid)

    susceptibility = rng.beta(1.2, 12, size=n_patients)          # per-patient sepsis tendency (~9%)
    s_lab = (rng.random(n) < susceptibility[pid - 1]).astype(int)  # sepsis label
    s = s_lab * effect                                             # effective signal strength

    df = pd.DataFrame({
        "Patient_ID": pid,
        "ICULOS": hour,
        "HR": 80 + 14 * s + rng.normal(0, 12, n),
        "O2Sat": np.clip(97 - 3 * s + rng.normal(0, 2, n), 70, 100),
        "Temp": 36.9 + 0.9 * s + rng.normal(0, 0.5, n),
        "SBP": 122 - 14 * s + rng.normal(0, 16, n),
        "MAP": 84 - 12 * s + rng.normal(0, 10, n),
        "Resp": np.clip(17 + 5 * s + rng.normal(0, 3.5, n), 6, 50),
        "WBC": np.clip(8.5 + 5 * s + rng.normal(0, 3, n), 1, None),
        "Lactate": 1.4 + 1.8 * s + np.abs(rng.normal(0, 0.7, n)),
        "Creatinine": 1.0 + 0.6 * s + np.abs(rng.normal(0, 0.4, n)),
        "Platelets": np.clip(240 - 60 * s + rng.normal(0, 55, n), 10, None),
        "Age": np.repeat(rng.integers(25, 90, n_patients), per)[:n],
        "Gender": np.repeat(rng.integers(0, 2, n_patients), per)[:n],
    })
    # ~5% missing values in labs, like real ICU data
    for c in ["WBC", "Lactate", "Creatinine", "Platelets"]:
        df.loc[rng.random(n) < 0.05, c] = np.nan
    df["SepsisLabel"] = s_lab
    return df.round(3)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_icu_10000.csv"
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    d = generate_synthetic_icu(rows)
    d.to_csv(out, index=False)
    print(f"Wrote {len(d)} rows to {out}  (sepsis prevalence {d.SepsisLabel.mean():.1%})")
