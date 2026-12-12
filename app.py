import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Patient Liver Health & Cirrhosis Risk Dashboard",
    page_icon="🩺",
    layout="wide",
)

# Custom styling for a clean medical dashboard look
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f4c5c 0%, #1b7f8e 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 18px rgba(15, 76, 92, 0.16);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            color: #e0f7fa;
        }
        .section-card {
            background-color: #f8fbfc;
            border: 1px solid #dce9ee;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .verdict-high {
            background-color: #fff2f0;
            border-left: 6px solid #cf1322;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #820014;
            margin-bottom: 0.8rem;
        }
        .verdict-low {
            background-color: #f6ffed;
            border-left: 6px solid #389e0d;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #135200;
            margin-bottom: 0.8rem;
        }
        .disclaimer-box {
            font-size: 0.85rem;
            color: #595959;
            background-color: #fafafa;
            border: 1px dashed #d9d9d9;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-top: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_ORDER = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphatase",
    "SGPT",
    "SGOT",
    "Total_Proteins",
    "Albumin",
    "AG_Ratio",
]

DEFAULT_VALUES = {
    "Age": 65,
    "Gender": "Female",
    "Total_Bilirubin": 0.7,
    "Direct_Bilirubin": 0.1,
    "Alkaline_Phosphatase": 187.0,
    "SGPT": 16.0,
    "SGOT": 18.0,
    "Total_Proteins": 6.8,
    "Albumin": 3.3,
    "AG_Ratio": 0.9,
}

HIGH_RISK_VALUES = {
    "Age": 62,
    "Gender": "Male",
    "Total_Bilirubin": 10.9,
    "Direct_Bilirubin": 5.5,
    "Alkaline_Phosphatase": 699.0,
    "SGPT": 64.0,
    "SGOT": 100.0,
    "Total_Proteins": 7.5,
    "Albumin": 3.2,
    "AG_Ratio": 0.74,
}

for key, val in DEFAULT_VALUES.items():
    if key not in st.session_state:
        st.session_state[key] = val


def apply_preset(preset: dict):
    for k, v in preset.items():
        st.session_state[k] = v


@st.cache_resource
def load_artifacts():
    bundle = joblib.load("model.pkl")
    model = None
    scaler = None
    algo_name = "Trained ML Classifier"

    if isinstance(bundle, dict):
        model = bundle.get("model") or bundle.get("classifier") or bundle.get("estimator")
        scaler = bundle.get("scaler")
        algo_name = bundle.get("algorithm") or bundle.get("model_name") or algo_name
    elif isinstance(bundle, (tuple, list)) and len(bundle) >= 2:
        model, scaler = bundle[0], bundle[1]
    else:
        model = bundle

    if model is not None and algo_name == "Trained ML Classifier":
        algo_name = type(model)._name_

    return model, scaler, algo_name


model, scaler, algo_name = load_artifacts()

# Header Banner
st.markdown(
    f"""
    <div class="main-header">
        <h1>🩺 Patient Liver Health &amp; Cirrhosis Risk Dashboard</h1>
        <p>Clinical Parameter Risk Assessment &bull; Model: <strong>{algo_name}</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.header("Quick Test Profiles")
    st.caption("Load sample clinical profiles with one click:")
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        st.button("Low Risk", use_container_width=True, on_click=apply_preset, args=(DEFAULT_VALUES,))
    with c_btn2:
        st.button("High Risk", use_container_width=True, on_click=apply_preset, args=(HIGH_RISK_VALUES,))

    st.divider()
    st.subheader("Clinical Parameters Guide")
    st.markdown(
        """
        * *Bilirubin:* Total & Direct (mg/dL)
        * *Enzymes:* Alkaline Phosphatase, SGPT, SGOT (U/L)
        * *Proteins:* Total Proteins, Albumin (g/dL) & A/G Ratio
        """
    )

col1, col2 = st.columns([1.15, 1], gap="large")

with col1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Enter Patient Clinical Inputs")

    r1_a, r1_b = st.columns(2)
    with r1_a:
        age_val = st.number_input("Age", min_value=1, max_value=120, step=1, key="Age")
    with r1_b:
        gender_val = st.selectbox("Gender", options=["Male", "Female"], key="Gender")

    r2_a, r2_b = st.columns(2)
    with r2_a:
        tb_val = st.number_input("Total_Bilirubin", min_value=0.0, max_value=100.0, step=0.1, format="%.2f", key="Total_Bilirubin")
    with r2_b:
        db_val = st.number_input("Direct_Bilirubin", min_value=0.0, max_value=50.0, step=0.1, format="%.2f", key="Direct_Bilirubin")

    r3_a, r3_b = st.columns(2)
    with r3_a:
        alp_val = st.number_input("Alkaline_Phosphatase", min_value=0.0, max_value=5000.0, step=1.0, format="%.1f", key="Alkaline_Phosphatase")
    with r3_b:
        sgpt_val = st.number_input("SGPT", min_value=0.0, max_value=5000.0, step=1.0, format="%.1f", key="SGPT")

    r4_a, r4_b = st.columns(2)
    with r4_a:
        sgot_val = st.number_input("SGOT", min_value=0.0, max_value=5000.0, step=1.0, format="%.1f", key="SGOT")
    with r4_b:
        tp_val = st.number_input("Total_Proteins", min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key="Total_Proteins")

    r5_a, r5_b = st.columns(2)
    with r5_a:
        alb_val = st.number_input("Albumin", min_value=0.0, max_value=15.0, step=0.1, format="%.2f", key="Albumin")
    with r5_b:
        ag_val = st.number_input("AG_Ratio", min_value=0.0, max_value=10.0, step=0.01, format="%.2f", key="AG_Ratio")

    run_btn = st.button("🔬 Run Prediction Analysis", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

gender_numeric = 1 if gender_val == "Male" else 0
numeric_inputs = {
    "Age": int(age_val),
    "Gender": int(gender_numeric),
    "Total_Bilirubin": float(tb_val),
    "Direct_Bilirubin": float(db_val),
    "Alkaline_Phosphatase": float(alp_val),
    "SGPT": float(sgpt_val),
    "SGOT": float(sgot_val),
    "Total_Proteins": float(tp_val),
    "Albumin": float(alb_val),
    "AG_Ratio": float(ag_val),
}

with col2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Analysis Verdict")

    if model is None:
        st.warning("Could not load model.pkl. Please verify the file in your project folder.")
    else:
        X_df = pd.DataFrame([numeric_inputs])[FEATURE_ORDER]
        X_prepared = scaler.transform(X_df) if scaler is not None else X_df

        pred = int(model.predict(X_prepared)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_prepared)[0]
            confidence = float(np.max(probs)) * 100.0
            cirrhosis_prob = float(probs[1]) * 100.0 if len(probs) > 1 else (confidence if pred == 1 else 100.0 - confidence)
        else:
            confidence = 100.0
            cirrhosis_prob = 100.0 if pred == 1 else 0.0

        if pred == 1:
            st.markdown(
                f"""
                <div class="verdict-high">
                    <h3 style="margin:0 0 0.3rem 0;">⚠️ High Risk of Liver Cirrhosis Detected</h3>
                    <p style="margin:0;"><strong>Model Confidence:</strong> {confidence:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="verdict-low">
                    <h3 style="margin:0 0 0.3rem 0;">✅ Low Risk / Healthy Patient Profile</h3>
                    <p style="margin:0;"><strong>Model Confidence:</strong> {confidence:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption("Estimated Cirrhosis Risk Probability")
        st.progress(min(max(cirrhosis_prob / 100.0, 0.0), 1.0), text=f"{cirrhosis_prob:.1f}% estimated risk indicator")

        if run_btn:
            st.toast("Prediction analysis updated.", icon="✅")

    st.divider()
    st.subheader("Patient Test Feature Summary")

    display_inputs = {
        "Age": int(round(float(numeric_inputs["Age"]))),
        "Gender": "Male" if int(round(float(numeric_inputs["Gender"]))) == 1 else "Female",
        "Total_Bilirubin": numeric_inputs["Total_Bilirubin"],
        "Direct_Bilirubin": numeric_inputs["Direct_Bilirubin"],
        "Alkaline_Phosphatase": numeric_inputs["Alkaline_Phosphatase"],
        "SGPT": numeric_inputs["SGPT"],
        "SGOT": numeric_inputs["SGOT"],
        "Total_Proteins": numeric_inputs["Total_Proteins"],
        "Albumin": numeric_inputs["Albumin"],
        "AG_Ratio": numeric_inputs["AG_Ratio"],
    }

    summary_df = pd.DataFrame.from_dict(display_inputs, orient="index", columns=["Entered Value"])
    summary_df["Entered Value"] = summary_df["Entered Value"].astype(str)
    st.dataframe(summary_df, use_container_width=True, height=390)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Note:</strong> This dashboard is for educational and decision-support demonstration purposes and is not a substitute for professional medical diagnosis.
    </div>
    """,
    unsafe_allow_html=True,
)
