"""
Pathos_App.py — Lightweight single-page variant of the PATHOS dashboard.

For the full dashboard (Research mode, WESAD demo, hardware status) use:
    streamlit run FINALAPP.py

This file provides the same model + serial pipeline in a minimal single-page
layout, kept for contexts where a simpler UI is preferred.

Model contract (same as FINALAPP.py / pathos.ipynb):
    Artifact  : wesad_model.pkl  (joblib VotingClassifier)
    Features  : 132 float32  — utils/feature_extraction.py
    Labels    : 0 = Baseline,  1 = Stress
    No separate scaler file.
"""

import os
import pickle
import warnings

import numpy as np
import streamlit as st

from utils.feature_extraction import FEATURE_NAMES, N_FEATURES, extract_windows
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
)

warnings.filterwarnings("ignore")

st.set_page_config(page_title="PATHOS", page_icon="🧠", layout="wide")
st.title("🧠 PATHOS — Stress Detection")
st.caption("Powered by WESAD physiological dataset · VotingClassifier (RF + HGB + SVM)")

# ── Load model (once, cached) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def _get_model():
    return load_model("wesad_model.pkl")

model, model_err = _get_model()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("Model status")
    if model is not None:
        info = model_summary(model)
        st.success(f"✅ {info['type']}")
        st.caption(f"{info['n_features']} features · {', '.join(info['classes'])}")
    else:
        st.error("❌ wesad_model.pkl not found")
        st.info("Run pathos.ipynb → save the model → refresh.")

    st.divider()

    st.subheader("Serial port (ESP32-C3)")
    ports = discover_ports()
    port  = st.selectbox("Port", ports) if ports else st.text_input("Port", "/dev/cu.usbmodem101")

    if st.button("Connect"):
        ser, err = open_port(port)
        if ser:
            st.session_state["serial"] = ser
            st.success("Connected")
        else:
            st.error(err)

    if "serial" in st.session_state:
        if st.button("Disconnect"):
            try:
                st.session_state["serial"].close()
            except Exception:
                pass
            del st.session_state["serial"]
            st.rerun()
        st.success(f"✅ {port}")

# ── Hardware compatibility banner ──────────────────────────────────────────────
st.warning(
    "**Current hardware (BME280) cannot supply the physiological signals "
    "required by the WESAD model.** "
    "Live inference is disabled. Use the Research section below to run "
    "the model on stored WESAD data.",
    icon="⚠️",
)

# ── Live sensor (BME280 readings, no model inference) ─────────────────────────
st.subheader("Live sensor — BME280 ambient readings")

if "serial" not in st.session_state:
    st.info("Connect the ESP32-C3 from the sidebar.")
else:
    if st.button("Read sensor", type="primary"):
        reading = read_sample(st.session_state["serial"])
        if reading:
            c1, c2, c3 = st.columns(3)
            c1.metric("Temperature", f"{reading.temperature:.2f} °C")
            c2.metric("Humidity",    f"{reading.humidity:.1f} %")
            c3.metric("Pressure",    f"{reading.pressure:.1f} hPa")
            st.caption("These values are NOT inputs to the WESAD model.")
        else:
            st.error("No reading received. Check USB and Serial Monitor is closed.")

st.divider()

# ── Research section — WESAD pkl inference ────────────────────────────────────
st.subheader("Research — WESAD pipeline demo")
st.caption(
    "Select a subject and run the exact same pipeline used in training. "
    "This is the model operating on its native physiological input domain."
)

if model is None:
    st.error("Model not loaded — cannot run demo.")
else:
    WESAD_PATH = "WESAD"
    available  = [
        s for s in [
            "S2","S3","S4","S5","S6","S7","S8",
            "S9","S10","S11","S13","S14","S15","S16","S17"
        ]
        if os.path.exists(os.path.join(WESAD_PATH, s, f"{s}.pkl"))
    ]

    if not available:
        st.error("WESAD pkl files not found in ./WESAD/")
    else:
        subj = st.selectbox("Subject", available, key="subj_simple")
        lbl_choice = st.radio("Window type", ["Baseline", "Stress"], horizontal=True)

        if st.button("Run inference", type="primary", key="run_simple"):
            pkl_path = os.path.join(WESAD_PATH, subj, f"{subj}.pkl")
            with st.spinner("Extracting features…"):
                with open(pkl_path, "rb") as fh:
                    data = pickle.load(fh, encoding="latin1")
                X_s, y_s = extract_windows(data["signal"]["chest"], data["label"])

            target = 0 if lbl_choice == "Baseline" else 1
            idxs   = np.where(y_s == target)[0]
            if len(idxs) == 0:
                st.warning(f"No {lbl_choice} windows found for {subj}.")
            else:
                idx        = int(np.random.choice(idxs))
                fv         = X_s[idx]
                true_lbl   = int(y_s[idx])
                label, conf, proba, err = predict(model, fv)

                if err:
                    st.error(err)
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Predicted",  LABEL_NAMES[label])
                    c2.metric("True label", LABEL_NAMES[true_lbl])
                    c3.metric("Confidence", f"{conf:.1%}")
                    correct = "✅ Correct" if label == true_lbl else "❌ Wrong"
                    st.info(correct)
