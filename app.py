"""DRIFT-SEPSIS dashboard.   Run:  streamlit run app.py"""
import os
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import plots
from config import Config
from metrics import adaptation_summary, add_cost_columns, compare, patient_level, utility_table
from model import MODEL_CHOICES
from pipeline import make_engine, prepare, run_all
from voice_alerts import VoiceAnnouncer, browser_speech_html

st.set_page_config(page_title="DRIFT-SEPSIS", page_icon="🩺", layout="wide")


@st.cache_resource
def get_announcer():
    return VoiceAnnouncer()


# ------------------------------------------------------------------ sidebar
SRC_PHYSIO = "PhysioNet folder / file path"
SRC_SYNTH = "Synthetic ICU (built-in, 10k rows)"
SRC_UPLOAD = "Upload CSV / one or more PSV files"
DESIGN_NATURAL = "Natural shift: train on set A, stream A then B"
DESIGN_RANDOM = "Random split + injected shift"

sb = st.sidebar
sb.title("⚙️ Settings")
sb.subheader("Data")
src_mode = sb.radio("Source", [SRC_PHYSIO, SRC_SYNTH, SRC_UPLOAD])
upload, path = None, None
natural, art_on_top = False, False
if src_mode == SRC_UPLOAD:
    upload = sb.file_uploader("ICU CSV / PSV files (PSV filename supplies patient ID)",
                              type=["csv", "psv"], accept_multiple_files=True)
elif src_mode == SRC_PHYSIO:
    path = sb.text_input("Folder with .psv files (sets A and B), or a single file", "physionet_data")
    sb.caption("Read straight from disk, so there is no need to upload files. "
               "The first load is slow; later loads use a cache file inside the folder.")
    design = sb.radio("Stream design", [DESIGN_NATURAL, DESIGN_RANDOM])
    natural = design == DESIGN_NATURAL
    if natural:
        art_on_top = sb.checkbox("Also inject an artificial shift on top", False)
max_stream = sb.slider("Max stream length (rows)", 2000, 100000, 20000, 1000)
plan_label = sb.radio("Stream plan", ["Single drift", "Recurring drift (A, B, A, B ...)"])
recurring = plan_label.startswith("Recurring")
n_segments = sb.slider("Regimes in the stream", 3, 8, 4, 1) if recurring else 4
order_label = sb.selectbox("Row order", ["Shuffled (independent rows)", "Patient by patient (time order)"],
                           help="Shuffled keeps rows independent, which the drift detector assumes. Patient-by-patient is "
                                "more realistic but needs much larger detector windows.")

history = sb.checkbox("Add 6-hour history features per patient", True,
                      help="Adds, for each vital, the change over the last 6 hours and the 6-hour average, plus how many labs "
                           "were measured so far and how long ago the last one was. Uses only the patient's own past hours.")

sb.subheader("Risk model")
model_name = sb.selectbox("Model", list(MODEL_CHOICES), format_func=lambda model: MODEL_CHOICES[model])

sb.subheader("Cost function")
cost_fp = sb.number_input("Cost of a false positive", 0.1, 100.0, 1.0, 0.5)
cost_fn = sb.number_input("Cost of a false negative", 0.1, 500.0, 10.0, 1.0)

sb.subheader("Alert objective")
obj_label = sb.radio("Optimise the threshold for", ["Minimise cost (FP / FN)", "Alarm budget (cap on alerts)"])
objective = "alarm_budget" if obj_label.startswith("Alarm") else "cost"
budget = sb.slider("Max alerts per 100 patient-hours", 1.0, 40.0, 10.0, 0.5, disabled=objective != "alarm_budget")

inject_active = (not natural) or art_on_top
sb.subheader("Injected distribution shift")
if not inject_active:
    sb.caption("Not used: the natural set A → set B shift is the drift. "
               "Tick 'Also inject an artificial shift' above to add one.")
d_mode = sb.selectbox("Shift type", ["under_detect", "over_alert"],
                      format_func=lambda m: "Risk scores drop (more missed sepsis)" if m == "under_detect"
                      else "Risk scores rise (more false alarms)", disabled=not inject_active)
d_mag = sb.slider("Shift magnitude (SD)", 0.3, 3.0, 1.0, 0.1, disabled=not inject_active)
d_start = sb.slider("Shift starts at (% of stream, random split only)", 20, 80, 50, 5, disabled=natural or recurring)
d_ramp = sb.slider("Gradual ramp (steps, 0 = abrupt)", 0, 500, 0, 25, disabled=not inject_active)

sb.subheader("Drift detector")
window = sb.slider("Rolling window", 100, 500, 200, 25)
z_thresh = sb.slider("Z threshold", 3.0, 8.0, 5.0, 0.5)

sb.subheader("Threshold optimizer")
opt_window = sb.slider("Optimizer window (labelled rows)", 300, 3000, 1000, 100)

sb.subheader("Adaptation")
warm = sb.checkbox("Warm start (reuse past drifts)", True,
                   help="On: remember each regime's threshold and restore it when the regime returns. Off: cold restart on every drift.")
match_dist = sb.slider("Memory match distance", 0.1, 2.0, 0.5, 0.05, disabled=not warm)

sb.subheader("Playback")
instant = sb.checkbox("Instant run (no animation)", False)
rows_per = sb.slider("Rows per refresh", 100, 1000, 500, 100)
delay = sb.slider("Delay per refresh (s)", 0.0, 1.0, 0.0, 0.05)

sb.subheader("Voice alerts")
voice_on = sb.checkbox("Enable voice alerts", True)
voice_mode = sb.selectbox("Voice output", ["Browser (this device)", "Server (pyttsx3)", "Both"])

cfg = Config(model_name=model_name, cost_fp=cost_fp, cost_fn=cost_fn, max_stream=max_stream,
             split_mode="set_shift" if natural else "random", artificial_drift=art_on_top,
             drift_mode=d_mode, drift_magnitude=d_mag, drift_start_frac=d_start / 100, drift_ramp=d_ramp,
             window=window, z_thresh=z_thresh, opt_window=opt_window,
             stream_plan="recurring" if recurring else "single", n_segments=n_segments,
             stream_order="patient" if order_label.startswith("Patient") else "shuffle",
             objective=objective, alarm_budget_per_100h=budget, warm_start=warm, memory_match_dist=match_dist,
             history_features=history)

# ------------------------------------------------------------------ header
st.title("🩺 DRIFT-SEPSIS")
st.caption("Drift-aware streaming system for real-time sepsis alert-threshold optimization — "
           "fixed threshold vs. automatically adapted threshold on the same patient stream.")
ss = st.session_state
for _k, _v in dict(started=False, running=False, finished=False, recs=[], events=[], gen=None,
                   bundle=None, run_cfg=None, engine=None, cmp=None).items():
    ss.setdefault(_k, _v)

b1, b2, _ = st.columns([1, 1, 6])
start = b1.button("🔄 Restart" if ss.started else "▶ Start stream", type="primary")
toggle = False
if ss.started and not ss.finished:
    toggle = b2.button("⏸ Pause" if ss.running else "▶ Resume")

status_ph = st.empty()
kpi_ph = st.empty()
c1, c2 = st.columns([3, 2])
with c1:
    risk_ph = st.empty()
with c2:
    thr_ph = st.empty()
c3, c4 = st.columns([3, 2])
with c3:
    st.markdown("**Incoming patient data (latest rows)**")
    table_ph = st.empty()
with c4:
    cost_ph = st.empty()
st.markdown("**Event log — drift, threshold updates, alerts**")
events_ph = st.empty()
why_ph = st.empty()
mem_ph = st.empty()
voice_ph = st.empty()
final_ph = st.container()


def show(fig, ph):
    with ph:
        st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render(bundle, recs, events, engine_i, cfg):
    df = add_cost_columns(pd.DataFrame(recs), cfg)
    last = df.iloc[-1]
    ev_notable = [e for e in events if e["type"] in ("drift", "threshold", "info")]

    drifting = any(e["type"] == "drift" and e["step"] > engine_i - 60 for e in events)
    if drifting:
        status_ph.error("🔴 DRIFT DETECTED — threshold being optimized")
    elif last.state == "WARMUP":
        status_ph.info("🟡 Building reference window (warm-up)")
    else:
        status_ph.success("🟢 NO DRIFT — using current threshold")

    with kpi_ph.container():
        k = st.columns(6)
        k[0].metric("Step", f"{engine_i + 1}/{len(bundle.scores)}")
        k[1].metric("Risk score", f"{last.score:.2f}")
        k[2].metric("Adaptive threshold", f"{last.thr_adaptive:.2f}",
                    f"{last.thr_adaptive - bundle.t0:+.2f} vs start" if abs(last.thr_adaptive - bundle.t0) > 1e-9 else None)
        k[3].metric("Fixed threshold", f"{last.thr_fixed:.2f}")
        k[4].metric("Alerts (adaptive)", int(df.alert_adaptive.sum()), f"fixed: {int(df.alert_fixed.sum())}", delta_color="off")
        k[5].metric("Cost A / F", f"{df.cost_adaptive.sum():.0f} / {df.cost_fixed.sum():.0f}")

    marks = bundle.drift_points or bundle.drift_start
    show(plots.fig_risk_stream(df, events, marks), risk_ph)
    show(plots.fig_threshold_history(df, events, marks), thr_ph)
    show(plots.fig_cumulative_cost(df, events, marks), cost_ph)

    lo = max(0, engine_i - 7)
    t = bundle.observed.iloc[lo:engine_i + 1][bundle.show_cols].round(2).copy()
    t.insert(0, "Patient", bundle.patients[lo:engine_i + 1])
    t["Risk"] = df.score.iloc[lo:engine_i + 1].round(3).values
    t["Alert (adaptive)"] = ["🚨" if a else "" for a in df.alert_adaptive.iloc[lo:engine_i + 1]]
    t["True sepsis"] = df.label.iloc[lo:engine_i + 1].values
    with table_ph:
        st.dataframe(t.iloc[::-1], hide_index=True, width="stretch")

    shown = [e for e in events if e["type"] != "search"]
    log = pd.DataFrame([{"Step": e["step"], "Event": e["message"]} for e in shown[-12:]][::-1])
    with events_ph:
        st.dataframe(log if len(log) else pd.DataFrame({"Step": [], "Event": []}), hide_index=True, width="stretch")

    drifts = [e for e in events if e["type"] == "drift"]
    with why_ph.container():
        if drifts:
            last_d = drifts[-1]
            st.markdown(f"**Why did drift fire? (latest, step {last_d['step']})**")
            if last_d.get("explain"):
                fig = plots.fig_drift_features(last_d["explain"], title="Features that shifted most (recent vs reference window)")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.caption("No feature-level explanation available for this drift.")
    eng = ss.get("engine")
    with mem_ph.container():
        if eng is not None and rcfg_warm() and len(eng.memory):
            st.markdown("**Drift memory: regimes the system has learned**")
            st.dataframe(pd.DataFrame(eng.memory.table()), hide_index=True, width="stretch")
    return df


def rcfg_warm():
    return bool(ss.run_cfg.warm_start) if ss.get("run_cfg") is not None else False


def shift_description(bundle):
    """Describe where the drift comes from (natural set A -> B shift, injected shift, or both)."""
    i = bundle.info
    cols = ", ".join(bundle.drift_cols)
    if i.get("stream_plan") == "recurring":
        txt = f"regime changes at steps {bundle.drift_points} ({'set A <-> set B' if i.get('split_mode') == 'set_shift' else 'injected shift on/off'})"
        return txt + (f" + artificial shift on {cols}" if cols else "")
    if i.get("split_mode") == "set_shift":
        txt = f"set B patients begin at step {bundle.drift_start} (natural shift)"
        return txt + (f" + artificial shift on {cols}" if cols else "")
    return f"shift injected at step {bundle.drift_start} on {cols}"


# ------------------------------------------------------------------ control actions
if start:                                   # (re)start from step 0
    source = None
    if src_mode == SRC_UPLOAD:
        if not upload:
            st.warning("Please upload a CSV or at least one PSV file first."); st.stop()
        if len(upload) > 1 and any(not str(f.name).lower().endswith(".psv") for f in upload):
            st.error("For multi-file upload, select PSV files only. Upload one CSV at a time.")
            st.stop()
        source = upload[0] if len(upload) == 1 else upload
    elif src_mode == SRC_PHYSIO:
        p = (path or "").strip()
        if not p or not os.path.exists(p):
            st.error(f"Path not found: '{p}'. Use the full path, e.g. D:/drift_sepsis/physionet_data, "
                     f"or start Streamlit from the project folder."); st.stop()
        source = p
    try:
        prep_progress = st.progress(0, text="Starting data preparation...")
        prep_status = st.empty()

        def update_prep_progress(stage, fraction, message):
            # Loading is 0-70%; preprocessing/training/prediction occupy the remaining range.
            if stage == "loading":
                overall = 0.70 * fraction
            elif stage == "preprocessing":
                overall = 0.72
            elif stage == "training":
                overall = 0.75
            elif stage == "prediction":
                overall = 0.93
            else:
                overall = 1.0
            prep_progress.progress(int(overall * 100), text=message)
            prep_status.caption(f"Preparation stage: {stage}")

        with st.spinner("Preparing the dataset and model..."):
            bundle = prepare(cfg, source, progress_callback=update_prep_progress)
        prep_progress.empty()
        prep_status.empty()
    except Exception as exc:
        st.error(f"Could not prepare data: {exc}"); st.stop()
    ss.bundle, ss.run_cfg = bundle, cfg     # freeze settings for this run
    ss.engine = make_engine(cfg, bundle)
    ss.gen = ss.engine.stream()
    ss.cmp = None
    ss.recs, ss.events = [], []
    ss.started, ss.running, ss.finished = True, True, False
    st.rerun()

if toggle:                                  # pause <-> resume
    ss.running = not ss.running
    st.rerun()

# ------------------------------------------------------------------ main loop
# The loop runs INSIDE one script run and updates the placeholders in place (no st.rerun per chunk),
# so nothing blinks. Clicking Pause/Restart interrupts the run; state lives in st.session_state.
def speak_filter(e):
    """Decide whether an event is spoken. High-risk alerts are also rate-limited by wall-clock time."""
    if not e.get("voice") or not voice_on or instant:
        return False
    if e["type"] == "high_risk":
        if time.time() - ss.get("last_hr_voice", 0.0) < 20:
            return False
        ss.last_hr_voice = time.time()
    return True


if ss.started:
    bundle, rcfg = ss.bundle, ss.run_cfg
    i = bundle.info
    st.info(f"Model: {MODEL_CHOICES[i['model']]} • Rows: {i['rows']:,} • features: {i['features']} • label: `{i['label_col']}` • sepsis prevalence: "
            f"{i['prevalence']:.1%} • model val AUC: {i['val_auc']:.3f} • start threshold: {bundle.t0:.2f} • "
            f"{shift_description(bundle)} • objective: {i['objective']}" +
            (f" ({rcfg.alarm_budget_per_100h:g} alerts/100h)" if i['objective'] == 'alarm_budget' else "") +
            f" • adaptation: {'warm start' if rcfg.warm_start else 'cold restart'}")
    n = len(bundle.scores)
    announcer = get_announcer() if voice_on and voice_mode in ("Server (pyttsx3)", "Both") else None
    df = None

    while ss.running and not ss.finished:
        pending = []
        for _ in range(n if instant else rows_per):
            try:
                r = next(ss.gen)
            except StopIteration:
                ss.finished, ss.running = True, False
                break
            ss.recs.append({k: v for k, v in r.items() if k != "events"})
            for e in r["events"]:
                ss.events.append(e)
                if speak_filter(e):
                    pending.append(e["voice"])
                    if announcer:
                        announcer.speak(e["voice"])
        if len(ss.recs) >= n:
            ss.finished, ss.running = True, False

        if ss.recs:
            df = render(bundle, ss.recs, ss.events, len(ss.recs) - 1, rcfg)
        if pending and voice_on and voice_mode in ("Browser (this device)", "Both"):
            pending = list(dict.fromkeys(pending))           # no duplicates inside one batch
            with voice_ph:
                _html = browser_speech_html(pending[-3:])
                if hasattr(st, "iframe"):                    # newer Streamlit
                    st.iframe(_html, height=1)
                else:                                        # older Streamlit
                    components.html(_html, height=0)
        if not ss.finished and not instant:
            time.sleep(delay)

    if df is None and ss.recs:                               # paused / already finished: draw once
        df = render(bundle, ss.recs, ss.events, len(ss.recs) - 1, rcfg)

    if ss.finished and df is not None:
        status_ph.success("✅ Stream finished")
        with final_ph:
            st.divider()
            st.subheader("Final comparison: Fixed vs Adaptive threshold")
            overall = compare(df, rcfg)
            post = compare(df, rcfg, start=bundle.drift_start)
            a_, b_ = st.columns(2)
            a_.markdown("**Entire stream**"); a_.dataframe(overall, width="stretch")
            b_.markdown("**After the drift point only**"); b_.dataframe(post, width="stretch")
            num = lambda r, c: float(pd.to_numeric(post.at[r, c], errors="coerce"))
            saved = 1.0 - num("Adaptive threshold", "Total cost") / max(num("Fixed threshold", "Total cost"), 1e-9)
            st.success(f"Adaptive thresholding changed post-drift cost by {-saved:+.1%} "
                       f"(FN {int(num('Fixed threshold', 'FN'))} → {int(num('Adaptive threshold', 'FN'))}, "
                       f"FP {int(num('Fixed threshold', 'FP'))} → {int(num('Adaptive threshold', 'FP'))}).")
            st.pyplot(plots.fig_bars(post, "After the drift point: Fixed vs Adaptive"))
            st.pyplot(plots.fig_rolling(df, ss.events, bundle.drift_start))
            st.subheader("Patient-level view")
            st.caption("Caught = a sepsis patient who got at least one alert during their sepsis-labelled hours. "
                       "False-alarm patients = share of non-sepsis patients who got at least one alert.")
            pl = patient_level(df, ordered=(rcfg.stream_order == "patient"))
            st.dataframe(pl, width="stretch")

            st.subheader("PhysioNet challenge utility")
            st.caption("Time-aware score from the PhysioNet/CinC 2019 challenge: alerts 6-12 hours before onset earn the most, "
                       "late alerts earn less, missed sepsis and false alarms are penalised. 1 = ideal timing, 0 = never alert. "
                       "Re-implemented from the challenge definition; verify against the official scorer before quoting it.")
            ut = utility_table(df)
            st.dataframe(ut, width="stretch")

            st.subheader("How each drift was handled")
            adapt = adaptation_summary(df, ss.events, rcfg)
            if len(adapt):
                st.dataframe(adapt, hide_index=True, width="stretch")
            else:
                st.caption("No drift was detected in this stream.")

            st.subheader("Warm start vs cold restart")
            st.caption("Re-runs the same stream (same model and scores) in both modes. "
                       "A cold restart searches the whole threshold grid on every drift; a warm start reuses what it learned.")
            if st.button("Run both modes and compare"):
                runs = {}
                for label, flag in (("cold", False), ("warm", True)):
                    c = replace(rcfg, warm_start=flag)
                    d_, ev_ = run_all(c, bundle)
                    runs[label] = {"table": adaptation_summary(d_, ev_, c),
                                   "post": compare(d_, c, start=bundle.drift_start)}
                ss.cmp = runs
            if ss.get("cmp"):
                cold, warm_ = ss.cmp["cold"], ss.cmp["warm"]
                if len(cold["table"]) and len(warm_["table"]):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Candidate thresholds evaluated per drift",
                              f"{warm_['table']['Search evals'].mean():.0f} warm", f"{cold['table']['Search evals'].mean():.0f} cold",
                              delta_color="off")
                    m2.metric("Steps until threshold settles",
                              f"{warm_['table']['Steps to converge'].mean():.0f} warm",
                              f"{cold['table']['Steps to converge'].mean():.0f} cold", delta_color="off")
                    m3.metric("Post-drift total cost",
                              f"{warm_['post'].at['Adaptive threshold', 'Total cost']:.0f} warm",
                              f"{cold['post'].at['Adaptive threshold', 'Total cost']:.0f} cold", delta_color="off")
                    fig = plots.fig_warm_cold(cold["table"], warm_["table"])
                    st.pyplot(fig)
                    plt.close(fig)
                    e1, e2 = st.columns(2)
                    e1.markdown("**Cold restart**"); e1.dataframe(cold["table"].drop(columns=["Top shifted features"]), hide_index=True, width="stretch")
                    e2.markdown("**Warm start**"); e2.dataframe(warm_["table"].drop(columns=["Top shifted features"]), hide_index=True, width="stretch")
                else:
                    st.info("No drift was detected in one of the runs, so there is nothing to compare.")

            d1, d2, d3 = st.columns(3)
            d1.download_button("⬇ Stream results (CSV)", df.to_csv(index=False), "stream_results.csv")
            d2.download_button("⬇ Metrics (CSV)", pd.concat({"overall": overall, "post_drift": post}).to_csv(), "metrics.csv")
            d3.download_button("⬇ Drift handling (CSV)", adapt.to_csv(index=False), "drift_handling.csv")
    elif not ss.running and df is not None:
        status_ph.warning(f"⏸ PAUSED at step {len(ss.recs)}/{n} — press Resume to continue or Restart to begin again")
else:
    st.write("Configure the settings in the sidebar and press **Start stream**. "
             "The default source is your local PhysioNet folder; choose 'Synthetic ICU' for the built-in "
             "10,000-row dataset instead.")