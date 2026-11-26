"""Streamlit demo: Early Disease Prediction.
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Early Disease Risk Predictor",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

bundle = joblib.load("models/xgboost_model.joblib")
pipe, FEATURES = bundle["model"], bundle["features"]

st.title("🩺 Early Disease Risk Predictor")
st.warning(
    "**Disclaimer:** This is an educational machine-learning demo trained on partly synthetic data. "
    "It must NOT be used for clinical diagnosis or treatment decisions. "
    "Always consult a qualified medical professional."
)

with st.sidebar:
    st.header("Patient inputs")
    age = st.slider("Age (years)", 18, 100, 45)
    bmi = st.slider("BMI (kg/m²)", 12.0, 60.0, 26.0, 0.1)
    bp = st.slider("Blood pressure - systolic (mmHg)", 60, 220, 120)
    glucose = st.slider("Glucose (mg/dL)", 40, 400, 100)
    chol = st.slider("Cholesterol (mg/dL)", 80, 500, 190)
    smoking = st.radio("Smoker?", ["No", "Yes"], horizontal=True)

row = pd.DataFrame([[age, bmi, bp, glucose, chol, 1 if smoking == "Yes" else 0]], columns=FEATURES)
prob = float(pipe.predict_proba(row)[0, 1])

st.subheader("Predicted risk")
c1, c2 = st.columns(2)
c1.metric("Disease-risk probability", f"{prob:.1%}")
level = "Low" if prob < 0.35 else "Moderate" if prob < 0.65 else "High"
c2.metric("Risk band", level)
st.progress(min(max(prob, 0.0), 1.0))

st.subheader("Why this prediction? (SHAP)")
imp = pipe.named_steps["imp"]
Xt = pd.DataFrame(imp.transform(row), columns=FEATURES)
explainer = shap.TreeExplainer(pipe.named_steps["m"])
sv = explainer.shap_values(Xt)[0]
contrib = pd.Series(sv, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(contrib.index, contrib.values, color=["#D1495B" if v > 0 else "#4C9F70" for v in contrib.values])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Impact on prediction (log-odds) - red raises risk, green lowers it")
st.pyplot(fig)
st.caption("Model: XGBoost, trained on 5,000 records (500 provided + 4,500 synthetic).")
