# DRIFT-SEPSIS
Drift-aware streaming system for real-time sepsis risk-threshold optimization.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py            # dashboard
python run_cli.py               # headless run -> ./outputs (plots + CSVs)
python generate_synthetic_data.py my_icu.csv 10000   # create a CSV like the prototype dataset
```
Use your own data in either of these ways:
- **Folder path (recommended for PhysioNet):** `python run_cli.py --data "D:/drift_sepsis/physionet_data"` or enter that folder path in the dashboard. The folder is searched recursively for `.psv` files.
- **Upload:** in the dashboard choose *Upload CSV / one or more PSV files*. You can upload one CSV, one PSV, or multiple PSV patient files together. Uploaded PSV filenames become patient IDs (`p0...` = set A, `p1...` = set B).

A single CSV upload should contain a patient-ID column if patient-wise splitting is required. A single PSV or multiple PSV uploads automatically receive patient IDs from their filenames.
PhysioNet/CinC 2019: unzip `training_setA` / `training_setB` and give the **folder** path — the `.psv` files are
merged automatically (label `SepsisLabel`, id = file name).

The CSV needs a binary sepsis column (auto-detected: `SepsisLabel, sepsis, label, target, ...`). A patient-id
column (`Patient_ID, patient_id, ...`) is optional but, if present, enables patient-wise splits and per-stay forward fill.

## Pipeline
1. **Stream preparation** – load, one-hot small categoricals, forward-fill within a stay, median-impute (train stats), split
   50% train / 20% validation / 30% test (patient-wise when ids exist). Test rows are shuffled to form the stream.
2. **Risk model** – StandardScaler + Logistic Regression (balanced) → probability 0–1. Trained **once**, never retrained.
3. **Start threshold** – chosen on validation data by minimising `C_FP·FP + C_FN·FN`; shared by both policies.
4. **Artificial shift** – from `drift_start`, the top-weighted vitals/labs are shifted by `magnitude × SD`
   (`under_detect`: scores drop → missed sepsis; `over_alert`: scores rise → false alarms). True labels are unchanged.
5. **Drift detector** (`drift_detector.py`) – rolling window vs. a frozen reference. Signals: (a) significant shift of mean
   log-odds risk (label-free) and (b) significant rise of rolling mean cost (uses labels). Re-baselines after each detection.
6. **Threshold optimiser** (`threshold_optimizer.py`) – grid-search 0.01…0.99 on the most recent labelled window, minimise the
   cost; a second refinement pass runs once the window is entirely post-drift. Skipped if too few positives.
7. **Evaluation** (`metrics.py`) – precision, recall, F1, TP/FP/FN/TN, total cost for Fixed vs Adaptive, overall and post-shift,
   plus rolling recall/precision and cumulative cost.
8. **Voice** – "Drift detected, optimizing threshold", "Threshold updated", "High sepsis risk detected" (rate-limited).
   *Browser* mode uses the Web Speech API (click Start first so the browser allows audio); *Server* mode uses offline pyttsx3.

## This dataset type: PhysioNet/CinC 2019 `.psv` files (one file per patient, one row per ICU hour)
Each file has 41 columns: 8 vitals, 26 labs (mostly `NaN`, a lab is only measured in a few hours), `Age`, `Gender`, `Unit1`, `Unit2`,
`HospAdmTime`, `ICULOS` (hour in ICU) and `SepsisLabel` (1 from 6 hours before onset). There is no patient-ID column, so the file name
is the patient ID, and `p0xxxxx` / `p1xxxxx` file names mark set A / set B. How the project handles this:
- **Missing values:** forward-fill inside each patient (causal), then fill what is still empty with medians learned on the training rows only.
- **Per-patient history features** (`history_features=True`): for HR, O2Sat, Temp, SBP, MAP and Resp the change over the last
  `history_hours` (6) hours and the 6-hour mean, plus labs measured so far and hours since the last lab. They look only at the
  patient's own past, so they are valid in a live stream.
- **Whole-patient streams:** the stream is built from complete patients, so every patient's time series is intact. Row order inside
  a regime is shuffled by default (independent rows, which the drift detector assumes). `--max-stream` is therefore approximate:
  patients are added until the target is reached.
- **No leakage:** patients are split between train / validation / stream, never rows.
- **PhysioNet challenge utility** (`metrics.utility_table`): time-aware score rewarding alerts 6-12 h before onset. Shown in the
  dashboard and written to `physionet_utility.csv`. It is re-implemented from the challenge definition, so verify it against the official
  `evaluate_sepsis_score.py` before quoting it as a challenge score.

## Using the full PhysioNet 2019 training sets A and B (~40,000 files)
Layout (any sub-folder names work, files are found recursively):
```
physionet_data/
    training_setA/p000001.psv ... p020643.psv      # set A (file names start with p0)
    training_setB/p100001.psv ... p120000.psv      # set B (file names start with p1)
```
The set is taken from the file name, so A and B can sit in the same folder too. How the data is used:
- **Train / validation / pre-drift stream:** patient-wise split of the set A patients (50 % / 20 % / 30 %).
- **Post-drift stream:** set B patients, so the natural drift is the move from one hospital system to the other.
- With `--plan recurring` the stream alternates held-out A, B, A, B ... so the memory bank can reuse what it learned.

Recommended commands (first run reads all PSV files and builds the Parquet cache, later runs are fast):
```bash
python run_cli.py --data physionet_data --model xgboost --plan recurring --max-stream 100000
python run_cli.py --data physionet_data --model xgboost --plan recurring --max-stream 100000 --objective alarm_budget --budget 10
python run_experiments.py --data physionet_data --model hgb --plan recurring --seeds 5 --max-stream 100000
```
`--max-stream 0` uses every held-out row. `--no-history` switches the history features off. If the natural A -> B shift is too small for the detector to fire, add `--artificial`
(injects a controlled shift on top) or lower `--z` (e.g. 4). The dashboard has the same controls in the sidebar.

## New in this version
**1. Warm start + drift memory** (`drift_memory.py`, `stream_engine.py`, `threshold_optimizer.py`)
- *Cold restart* (`warm_start=False`): every drift triggers an exhaustive sweep of the 99-point threshold grid.
- *Warm start* (`warm_start=True`, default): the engine remembers each operating regime (a small label-free signature of the
  risk-score stream) together with the threshold that was confirmed on labelled data. A regime is recognised
  `memory_sig_window` rows after a detection; its stored threshold is restored with **no new labels**, and every search is a local,
  expanding search around the current threshold instead of a full sweep.
- Convergence is measured as **candidate thresholds evaluated per drift** and **steps until the threshold settles**
  (`metrics.adaptation_summary`). The optimality gap of the local search is logged in each `search` event.
- Use `stream_plan="recurring"` (A, B, A, B ... regimes) so there is something to reuse; with a single drift a warm start has no past to draw on.

**2. Alarm budget** (`objective="alarm_budget"`, `alarm_budget_per_100h`): instead of guessing a cost ratio, catch as much sepsis as
possible while alerts stay under a cap per 100 patient-hours (one stream row = one patient-hour). The same objective picks the start
threshold, so the fixed baseline gets the same budget.

**3. Explainable drift** (`drift_explainer.py`): every drift event lists the features that moved most (standardised mean difference,
recent window vs the detector's reference window), shown in the event log, a bar chart and `drift_explanations.csv`.

**Evaluation additions** (`metrics.py`): alerts per 100 patient-hours, false-alarm rate, missed-sepsis rate, a patient-level view
(patient sensitivity, false-alarm patients, alert delay) and a per-drift handling table.

**Experiments** (`run_experiments.py`): Fixed vs Adaptive-cold vs Adaptive-warm over several seeds (each seed re-splits patients,
retrains and rebuilds the stream), reported as mean ± SD with a paired warm-minus-cold comparison.

```bash
python run_cli.py --data physionet_data --plan recurring --warm on          # one run + warm-vs-cold comparison
python run_cli.py --data physionet_data --objective alarm_budget --budget 10
python run_experiments.py --data physionet_data --seeds 5 --model hgb        # validation over seeds
pytest -q tests                                                              # unit checks
```

## Limitations to state in the report
- **Patient-by-patient order breaks the detector's independence assumption.** A 200-row window then holds ~5 patients. In testing, the
  default windows false-fired repeatedly, and with a clustering correction (`cluster_correction`) missed real drifts. The default is therefore
  `stream_order="shuffle"`; patient order needs much larger `window` / `ref_size`.
- **Warm start saves search effort, not necessarily time-to-settle.** The restored threshold can sit a few grid steps from where labelled
  data finally puts it. Candidate evaluations are cheap with the exact sorted-score search, so the saving is in evaluations, not seconds;
  it would matter more with a costlier objective.
- **Regime matching is a simple 2-number signature** (mean and spread of the log-odds). `memory_match_dist` needs tuning on real data and
  similar regimes with different best thresholds can be confused.
- Sepsis labels are scarce and clustered in few patients, so detection-time searches (200 rows) often have too few positives and are skipped;
  the refine pass uses the last `opt_window` rows, which can still contain pre-drift rows.
- The development tests used synthetic PhysioNet-format files built to look like the real layout, not the real challenge data.
- Delete `tempCodeRunnerFile.py` if it appears: VS Code's Code Runner creates it when you run a selection, and it is not part of the project.

## Files
| File | Role |
|---|---|
| `app.py` | Streamlit dashboard |
| `config.py` | all parameters |
| `data_utils.py` | loading, column detection, preprocessing, splitting, drift injection |
| `generate_synthetic_data.py` | 10,000-row synthetic ICU generator |
| `model.py` | Logistic Regression pipeline |
| `drift_detector.py` | rolling-window drift detector (with optional patient-clustering correction) |
| `threshold_optimizer.py` | cold / warm threshold search; cost and alarm-budget objectives |
| `drift_memory.py` | memory bank of past regimes and their confirmed thresholds |
| `drift_explainer.py` | which features shifted when drift fired |
| `run_experiments.py` | multi-seed Fixed vs cold vs warm validation |
| `tests/test_core.py` | unit checks for the new modules |
| `stream_engine.py` | row-by-row streaming loop (fixed + adaptive in lock-step) |
| `metrics.py`, `plots.py` | evaluation and Matplotlib figures |
| `pipeline.py` | end-to-end preparation helper |
| `voice_alerts.py` | browser + pyttsx3 voice |
| `run_cli.py` | headless run that saves figures/CSVs |

## Assumptions / honest limitations (good viva points)
- Labels are assumed to arrive right after each prediction (real ICUs have delay; the label-free score-shift signal still works).
- The shift is synthetic (calibration/covariate shift); real PhysioNet data may show weaker drift on its own.
- Only one drift episode is tracked at a time (detector re-baselines for ~500 steps after each detection).
- Threshold adaptation fixes decision cut-off only; it cannot fix a model whose ranking (AUC) has collapsed.


## Using your own PhysioNet PSV files (Windows)
```powershell
# Dashboard: enter the folder path in the sidebar, then press Start
streamlit run app.py

# CLI: use your actual folder; no synthetic data is generated
python run_cli.py --data "D:\\drift_sepsis\\physionet_data" --model xgboost --plan recurring --warm on --max-stream 100000

# If you have only set B in a separate folder, point --data to that folder.
# For the strongest regime-memory demonstration, use both A and B and --plan recurring.
```

**Warm start is enabled by default.** At each detected drift the adaptive policy first searches locally around the current threshold. After enough post-drift labelled rows arrive, it stores the confirmed threshold in the drift memory bank. When a previously seen score regime returns, it restores that regime's saved threshold and continues with local refinement. Use `--warm off` for the cold-start comparison. The dashboard exposes the same setting with *Warm start (reuse past drifts)*.


## Fast start (no more long waiting at "preprocessing")

The slow step was `split_by_set` / `split_indices`: they used `np.isin()` on ~1.5 million text patient IDs, which
sorts Python strings and could take many minutes on the full PhysioNet data. It now uses integer patient codes
(same split as before, ~0.1 s). The per-column `X.iloc[tr][c]` copy in `pipeline.py` was also removed.

On top of that, the expensive part of `prepare()` (features, split, trained model) is cached next to the data in
`_drift_sepsis_parquet_cache/core_*.pkl`. First Start builds it, every later Start loads it in a few seconds.

    python prebuild_cache.py D:\drift_sepsis\physionet_data      # run once before the demo / final

Changing stream length, drift sliders or detector settings does not rebuild it; changing the data, model, split
mode, history features, costs or objective does (automatically). To force a rebuild, delete the `core_*.pkl` files.
