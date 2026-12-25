import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Estimasi Nilai Ujian", layout="wide")


@st.cache_resource
def load():
    model = joblib.load(BASE / "model_exam_score.joblib")
    meta = json.loads((BASE / "metadata.json").read_text())
    return model, meta


model, meta = load()
if sklearn.__version__ != meta["sklearn_version"]:
    st.warning(f"Versi scikit-learn berbeda dengan saat training ({meta['sklearn_version']}). Pasang requirements.txt.")
st.title("Estimasi Nilai Ujian Siswa")
m = meta["metrics"]
st.caption(f"Model: {meta['model_name']} | MAE {m['MAE']:.2f} | RMSE {m['RMSE']:.2f} | R2 {m['R2']:.2f}")

with st.form("input"):
    cols = st.columns(3)
    data = {}
    for i, name in enumerate(meta["columns"]):
        label = name.replace("_", " ")
        with cols[i % 3]:
            if name in meta["numeric"]:
                lo, hi, default = meta["numeric"][name]
                data[name] = st.number_input(label, lo, hi, default)
            else:
                data[name] = st.selectbox(label, meta["categorical"][name])
    submitted = st.form_submit_button("Estimasi Nilai")

if submitted:
    score = float(model.predict(pd.DataFrame([data]))[0])
    st.metric("Estimasi Exam Score", f"{min(max(score, 0), 100):.1f}")
    st.info("Hasil ini perkiraan statistik, bukan penentu kemampuan siswa.")
