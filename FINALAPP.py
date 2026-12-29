"""
FINALAPP.py — PATHOS Stress Detection Dashboard
================================================
Streamlit interface for the WESAD-trained stress detection pipeline.

Model contract (from pathos.ipynb):
    Artifact  : wesad_model.pkl  (joblib VotingClassifier — RF + HGB + SVM)
    Features  : 132 float32 values — see utils/feature_extraction.py
    Labels    : 0 = Baseline,  1 = Stress
    No separate scaler: SVM wraps its own StandardScaler internally.

Hardware note (current prototype: ESP32-C3 + BME280):
    The BME280 provides ambient temperature, humidity, and pressure.
    The WESAD model requires ECG, EDA, EMG, Respiration, Temperature, and
    3-axis ACC at 700 Hz — none of which the BME280 produces.
    Live WESAD inference is therefore disabled until hardware is upgraded.
    The Research tab demonstrates the full pipeline using stored WESAD data.

Usage:
    streamlit run FINALAPP.py
"""

import os
import pickle
import time
import warnings
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st

from utils.feature_extraction import (
    FEATURE_NAMES,
    N_FEATURES,
    WESAD_FS,
    WIN_N,
    extract_windows,
)
from utils.inference import (
    LABEL_COLORS,
    LABEL_NAMES,
    load_model,
    model_summary,
    predict,
)
from utils.serial_parser import (
    discover_ports,
    open_port,
    read_sample,
    parse_line,
)

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PATHOS",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH  = "wesad_model.pkl"
WESAD_PATH  = "WESAD"
SUBJECTS    = [
    "S2",  "S3",  "S4",  "S5",  "S6",  "S7",  "S8",
    "S9",  "S10", "S11", "S13", "S14", "S15", "S16", "S17",
]

# Sensors the current BME280 hardware provides
AVAILABLE_SIGNALS = {"Temp_ambient", "Humidity", "Pressure"}
# Signals the WESAD model requires
REQUIRED_SIGNALS  = {"ECG", "EDA", "EMG", "Resp", "Temp_skin", "ACC"}
MISSING_SIGNALS   = REQUIRED_SIGNALS - AVAILABLE_SIGNALS   # all 6

HARDWARE_COMPATIBLE = len(MISSING_SIGNALS) == 0   # False with BME280


# ── Session-state helpers ──────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "model":       None,
        "model_error": None,
        "serial":      None,
        "hw_sensors":  [],
        "readings":    deque(maxlen=120),   # up to 2 min of BME280 readings
        "session_start": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Cached model loading ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading WESAD model…")
def _load_model_cached():
    return load_model(MODEL_PATH)


# ── Load model once ────────────────────────────────────────────────────────────
if st.session_state["model"] is None and st.session_state["model_error"] is None:
    m, err = _load_model_cached()
    st.session_state["model"]       = m
    st.session_state["model_error"] = err


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🧠 PATHOS")
    st.caption("Physiological Stress Detection")

    # ── Model status ──────────────────────────────────────────────────────────
    st.subheader("Model")
    if st.session_state["model"] is not None:
        info = model_summary(st.session_state["model"])
        st.success(f"✅ {info['type']} loaded")
        st.caption(f"Estimators: {', '.join(info['estimators'])}")
        st.caption(f"Input features: {info['n_features']}")
        st.caption(f"Classes: {', '.join(info['classes'])}")
    else:
        err = st.session_state["model_error"] or "Unknown error"
        st.error("❌ Model not loaded")
        st.warning(err)
        with st.expander("How to fix"):
            st.markdown(
                "1. Open **pathos.ipynb** in Jupyter  \n"
                "2. Run all cells (takes ~10 min for LOSO + final model)  \n"
                "3. `wesad_model.pkl` will be saved to this folder  \n"
                "4. Refresh this page"
            )

    st.divider()

    # ── Serial connection ──────────────────────────────────────────────────────
    st.subheader("Hardware (ESP32-C3 + BME280)")

    ports = discover_ports()
    if ports:
        sel_port = st.selectbox("Serial port", ports)
    else:
        sel_port = st.text_input("Serial port (manual)", "/dev/cu.usbmodem101")

    col_a, col_b = st.columns(2)
    if col_a.button("Connect", use_container_width=True):
        ser, err = open_port(sel_port)
        if ser:
            st.session_state["serial"] = ser
            st.session_state["session_start"] = time.time()
            st.rerun()
        else:
            st.error(f"Connection failed: {err}")

    if st.session_state["serial"] is not None:
        if col_b.button("Disconnect", use_container_width=True):
            try:
                st.session_state["serial"].close()
            except Exception:
                pass
            st.session_state["serial"] = None
            st.rerun()
        st.success(f"✅ Connected — {sel_port}")
    else:
        st.info("Not connected")

    st.divider()

    # ── Hardware compatibility notice ──────────────────────────────────────────
    st.subheader("Sensor compatibility")
    compat_df = pd.DataFrame([
        {"Signal": "ECG",          "Status": "❌ Missing", "Required": True},
        {"Signal": "EDA / GSR",    "Status": "❌ Missing", "Required": True},
        {"Signal": "EMG",          "Status": "❌ Missing", "Required": True},
        {"Signal": "Respiration",  "Status": "❌ Missing", "Required": True},
        {"Signal": "Skin Temp",    "Status": "❌ Missing", "Required": True},
        {"Signal": "ACC (3-axis)", "Status": "❌ Missing", "Required": True},
        {"Signal": "Temp (ambient)","Status":"✅ BME280",  "Required": False},
        {"Signal": "Humidity",     "Status": "✅ BME280",  "Required": False},
        {"Signal": "Pressure",     "Status": "✅ BME280",  "Required": False},
    ])
    st.dataframe(compat_df, use_container_width=True, hide_index=True)
    st.caption(
        "Live WESAD inference requires the 6 ❌ signals above. "
        "Use the Research tab to run the model on stored WESAD data."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_live, tab_research, tab_about = st.tabs(
    ["📡 Live Sensor", "🔬 Research / WESAD Demo", "ℹ️ About"]
)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Live Sensor (BME280)
# ──────────────────────────────────────────────────────────────────────────────
with tab_live:
    st.header("Live Sensor — ESP32-C3 + BME280")

    st.warning(
        "**Hardware limitation:** The current BME280 sensor provides ambient "
        "temperature, humidity, and pressure. The WESAD stress model requires "
        "6 physiological signals (ECG, EDA, EMG, Respiration, Skin Temperature, "
        "and 3-axis Accelerometer). **WESAD inference is disabled for this hardware.** "
        "Use the Research tab to see the full pipeline in action.",
        icon="⚠️",
    )

    if st.session_state["serial"] is None:
        st.info("Connect the ESP32-C3 from the sidebar to read sensor data.")
        st.stop()

    @st.fragment(run_every=2)
    def _live_fragment():
        ser = st.session_state.get("serial")
        if ser is None:
            st.warning("Serial disconnected.")
            return

        reading = read_sample(ser, max_attempts=20)
        if reading is None:
            st.error("No valid reading received. Check sensor and USB connection.")
            return

        st.session_state["readings"].appendleft({
            "time":        time.time(),
            "temperature": reading.temperature,
            "humidity":    reading.humidity,
            "pressure":    reading.pressure,
        })

        c1, c2, c3 = st.columns(3)
        c1.metric("Temperature", f"{reading.temperature:.2f} °C")
        c2.metric("Humidity",    f"{reading.humidity:.1f} %RH")
        c3.metric("Pressure",    f"{reading.pressure:.1f} hPa")

        hist = list(st.session_state["readings"])
        if len(hist) >= 2:
            df_hist = pd.DataFrame(hist).set_index("time")
            df_hist.index = pd.to_datetime(df_hist.index, unit="s")
            st.line_chart(df_hist[["temperature", "humidity"]])

    _live_fragment()


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Research / WESAD Demo
# ──────────────────────────────────────────────────────────────────────────────
with tab_research:
    st.header("Research Mode — WESAD Pipeline Demo")
    st.markdown(
        "This tab demonstrates the complete inference pipeline using stored WESAD data. "
        "Select a subject, choose a window, and run the model. This is exactly the same "
        "pipeline that would run in production with the correct hardware."
    )

    if st.session_state["model"] is None:
        st.error("Model not loaded. Train and save `wesad_model.pkl` via pathos.ipynb.")
        st.stop()

    # ── Subject selector ──────────────────────────────────────────────────────
    available_subjects = [
        s for s in SUBJECTS
        if os.path.exists(os.path.join(WESAD_PATH, s, f"{s}.pkl"))
    ]
    if not available_subjects:
        st.error(f"No WESAD pkl files found in '{WESAD_PATH}/'. "
                 "Ensure the WESAD dataset is in the project folder.")
        st.stop()

    col_subj, col_win = st.columns([1, 1])
    with col_subj:
        subj = st.selectbox("Subject", available_subjects)
    with col_win:
        window_mode = st.radio("Window", ["Random baseline", "Random stress", "First baseline", "First stress"])

    if st.button("Run inference on selected window", type="primary"):
        pkl_path = os.path.join(WESAD_PATH, subj, f"{subj}.pkl")
        with st.spinner(f"Loading {subj} and extracting features…"):
            try:
                with open(pkl_path, "rb") as fh:
                    data = pickle.load(fh, encoding="latin1")

                X_subj, y_subj = extract_windows(
                    data["signal"]["chest"], data["label"]
                )

                if len(X_subj) == 0:
                    st.error(f"No valid windows found for {subj}.")
                    st.stop()

                # Pick window index based on mode
                baseline_idx = np.where(y_subj == 0)[0]
                stress_idx   = np.where(y_subj == 1)[0]

                if "random" in window_mode.lower() and "baseline" in window_mode.lower():
                    if len(baseline_idx) == 0:
                        st.warning("No baseline windows for this subject."); st.stop()
                    idx = int(np.random.choice(baseline_idx))
                elif "random" in window_mode.lower() and "stress" in window_mode.lower():
                    if len(stress_idx) == 0:
                        st.warning("No stress windows for this subject."); st.stop()
                    idx = int(np.random.choice(stress_idx))
                elif "first" in window_mode.lower() and "baseline" in window_mode.lower():
                    if len(baseline_idx) == 0:
                        st.warning("No baseline windows."); st.stop()
                    idx = int(baseline_idx[0])
                else:
                    if len(stress_idx) == 0:
                        st.warning("No stress windows."); st.stop()
                    idx = int(stress_idx[0])

                fv          = X_subj[idx]
                true_label  = int(y_subj[idx])
                label, conf, proba, err = predict(st.session_state["model"], fv)

            except Exception as exc:
                st.error(f"Error during inference: {exc}")
                st.stop()

        if err:
            st.error(f"Inference error: {err}")
        else:
            # ── Results ──────────────────────────────────────────────────────
            correct = (label == true_label)
            color   = LABEL_COLORS[label]

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Predicted",    LABEL_NAMES[label])
            r2.metric("True label",   LABEL_NAMES[true_label])
            r3.metric("Confidence",   f"{conf:.1%}")
            r4.metric("Correct?",     "✅ Yes" if correct else "❌ No")

            # Probability bar
            prob_df = pd.DataFrame({
                "Class":       list(LABEL_NAMES.values()),
                "Probability": proba,
            })
            st.bar_chart(prob_df.set_index("Class"))

            # Feature snapshot (top-10 by value magnitude)
            feat_df = pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Value":   fv,
            }).nlargest(10, "Value")
            with st.expander("Top-10 feature values (by magnitude)"):
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

            # Subject window summary
            with st.expander(f"{subj} window breakdown"):
                st.write(
                    f"Total windows: **{len(y_subj)}**  |  "
                    f"Baseline: **{int(np.sum(y_subj==0))}**  |  "
                    f"Stress: **{int(np.sum(y_subj==1))}**"
                )
                st.caption(
                    f"Window {idx+1}/{len(y_subj)} selected. "
                    f"60 s window at {WESAD_FS} Hz = {WIN_N:,} samples."
                )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — About
# ──────────────────────────────────────────────────────────────────────────────
with tab_about:
    st.header("About PATHOS")

    st.markdown("""
**PATHOS** is an AI-powered physiological stress detection system targeting
accessibility for autism and wellness monitoring.

---
### Pipeline (from `pathos.ipynb`)
```
WESAD .pkl file
  └─ 6 signals at 700 Hz (ECG, EDA, EMG, Resp, Temp, ACC)
       └─ SOS bandpass/lowpass filtering
            └─ 60-second windows (50% overlap, ≥95% label purity)
                 └─ 132 features per window
                      └─ VotingClassifier (RF + HGB + SVM)
                           └─ 0 = Baseline  /  1 = Stress
```

### Label Encoding
| Value | Meaning |
|-------|---------|
| `0`   | Baseline (calm, neutral) |
| `1`   | Stress (TSST protocol) |

### Feature Vector (132 dimensions)
| Block        | Features | Source |
|--------------|----------|--------|
| ECG          | 20       | 15 time-domain + 5 spectral |
| EDA          | 23       | 20 + 3 SCR proxy features |
| EMG          | 20       | 15 time-domain + 5 spectral |
| Resp         | 20       | 15 time-domain + 5 spectral |
| Temp         | 20       | 15 time-domain + 5 spectral |
| ACC magnitude| 20       | 15 time-domain + 5 spectral |
| ACC axes     |  6       | mean + std per axis (x,y,z) |
| ACC corr     |  3       | Pearson r for xy, xz, yz |

### Model
`VotingClassifier(voting='soft')` with three sub-estimators:
- `RandomForestClassifier(n_estimators=500, class_weight='balanced')`
- `HistGradientBoostingClassifier(max_iter=300, max_depth=6)`
- `Pipeline([StandardScaler, SVC(C=10, kernel='rbf')])`

No separate scaler artifact — the SVM's `StandardScaler` is internal.

### Current Hardware vs Model Requirements
| Signal       | Required by model | BME280 provides |
|--------------|:-----------------:|:---------------:|
| ECG          | ✅                 | ❌              |
| EDA / GSR    | ✅                 | ❌              |
| EMG          | ✅                 | ❌              |
| Respiration  | ✅                 | ❌              |
| Skin Temp    | ✅                 | ❌              |
| ACC (3-axis) | ✅                 | ❌              |
| Ambient Temp | ❌ (not in model) | ✅              |
| Humidity     | ❌ (not in model) | ✅              |
| Pressure     | ❌ (not in model) | ✅              |

Live physiological inference requires a sensor upgrade. The Research tab
runs the full pipeline on stored WESAD data to demonstrate model capability.
""")

    with st.expander("Dependencies"):
        st.code(
            "scipy>=1.10\nscikit-learn>=1.3\nnumpy\npandas\n"
            "joblib\nstreamlit\npyserial\nmatplotlib\nseaborn",
            language="text",
        )

    with st.expander("Quick start"):
        st.markdown("""
1. `pip install -r requirements.txt`
2. Open `pathos.ipynb`, run all cells → creates `wesad_model.pkl`
3. `streamlit run FINALAPP.py`
4. Use the **Research** tab to run the WESAD demo
5. Use the **Live Sensor** tab to monitor BME280 readings
""")
