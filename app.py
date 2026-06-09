from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="JOA25 Pre-intraoperative Risk Model", layout="wide")
BASE = Path(__file__).resolve().parent

bundle = joblib.load(BASE / "final_best_model_SVM_Kernel_JOA25.joblib")
meta = json.loads((BASE / "model_metadata.json").read_text(encoding="utf-8"))

pre = bundle["preprocessor"]
model = bundle["model"]
features = bundle["features"]
threshold = float(bundle.get("threshold", 0.5))

st.title(meta["app_title"])
st.caption("Online calculator for predicting severe early poor recovery, defined as early JOA improvement rate <25%.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Validation AUC", meta.get("validation_auc_ci", "NA"))
m2.metric("Accuracy", f"{meta.get('validation_accuracy', 0):.3f}")
m3.metric("Sensitivity", f"{meta.get('validation_sensitivity', 0):.3f}")
m4.metric("Specificity", f"{meta.get('validation_specificity', 0):.3f}")

st.markdown("---")
tab1, tab2 = st.tabs(["Calculator", "Model information"])

with tab1:
    with st.form("risk_form"):
        st.subheader("Enter patient variables")
        cols = st.columns(2)
        values = {}

        for i, f in enumerate(meta["categorical_features"]):
            with cols[i % 2]:
                opts = f["options"]
                idx = opts.index(f["default"]) if f["default"] in opts else 0
                values[f["name"]] = st.selectbox(f["name"], opts, index=idx)

        offset = len(meta["categorical_features"])
        for j, f in enumerate(meta["numeric_features"]):
            with cols[(offset + j) % 2]:
                default_val = float(f["default"]) if f["default"] is not None else 0.0
                fmt = "%.4f" if abs(default_val) < 10 else "%.2f"
                values[f["name"]] = st.number_input(
                    f["name"],
                    value=default_val,
                    step=0.1,
                    format=fmt,
                    help=f"Observed range: {f['min']} to {f['max']}"
                )

        submitted = st.form_submit_button("Calculate risk", use_container_width=True)

    if submitted:
        row = pd.DataFrame([values], columns=features)
        prob = float(model.predict_proba(pre.transform(row))[:, 1][0])
        if prob >= threshold:
            risk = "High risk"
            color = "#B42318"
        elif prob >= 0.30:
            risk = "Intermediate risk"
            color = "#B54708"
        else:
            risk = "Low risk"
            color = "#067647"

        st.subheader("Prediction result")
        r1, r2 = st.columns(2)
        r1.metric("Predicted probability", f"{prob*100:.1f}%")
        r2.metric("Risk group", risk)
        st.progress(min(max(prob, 0.0), 1.0))
        st.markdown(
            f"<div style='padding:0.9rem 1rem;border-radius:12px;background:#F8FAFC;border:1px solid #E5E7EB'>"
            f"<b>Interpretation</b><br>"
            f"Probability of early JOA improvement rate &lt;25%: <span style='color:{color};font-weight:700'>{prob:.3f}</span><br>"
            f"Decision threshold for high risk: <b>{threshold:.2f}</b>."
            f"</div>",
            unsafe_allow_html=True
        )

with tab2:
    st.write("**Model:**", meta["model_name"])
    st.write("**Outcome:**", meta["positive_class_definition"])
    st.write("**Clinical definition:**", meta["clinical_definition"])
    st.write("**Training cohort size:**", meta["training_n"])
    st.write("**Validation cohort size:**", meta["validation_n"])
    st.write("**Raw input variables:**", meta["features_used_n"])
    st.write("**Validation AUC (95% CI):**", meta.get("validation_auc_ci", "NA"))
    st.info("This app is intended for research support and should be interpreted together with clinical judgment.")
