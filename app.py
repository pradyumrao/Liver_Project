import streamlit as st
import pandas as pd
import joblib

# Load trained model
data = joblib.load("model.pkl")
model = data["model"]
scaler = data["scaler"]
features = data["feature_names"]

st.set_page_config(page_title="Liver Cirrhosis Predictor", page_icon="🩺", layout="wide")

st.title("🩺 Patient Liver Health & Cirrhosis Risk Dashboard")
st.write(f"Algorithm Selected: *{data['model_name']}*")

st.sidebar.header("📋 Patient Clinical Inputs")

user_inputs = {}

# Custom inputs for better user experience
for col in features:
    if "gender" in col.lower():
        gender_choice = st.sidebar.selectbox("Gender", options=["Male", "Female"])
        user_inputs[col] = 1 if gender_choice == "Male" else 0
    elif "age" in col.lower():
        user_inputs[col] = st.sidebar.slider(f"{col} (years)", 1, 100, 45)
    else:
        user_inputs[col] = st.sidebar.number_input(f"{col}", value=1.0, step=0.1)

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("🔍 Run Prediction Analysis", use_container_width=True):
        input_df = pd.DataFrame([user_inputs])
        scaled_inputs = scaler.transform(input_df)
        
        pred = model.predict(scaled_inputs)[0]
        prob = model.predict_proba(scaled_inputs)[0]
        risk_score = max(prob) * 100
        
        st.subheader("Analysis Verdict")
        if pred == 1:
            st.error(f"⚠️ *High Risk of Liver Cirrhosis Detected\n\nModel Confidence: *{risk_score:.1f}%**")
        else:
            st.success(f"✅ *Low Risk / Healthy Patient Profile\n\nModel Confidence: *{risk_score:.1f}%**")

with col2:
    st.subheader("Patient Test Feature Summary")
    input_df = pd.DataFrame([user_inputs])
    summary_df = input_df.T.rename(columns={0: "Entered Value"}).astype(object)
    if "Age" in summary_df.index and pd.notna(summary_df.loc["Age", "Entered Value"]):
        summary_df.loc["Age", "Entered Value"] = int(round(float(summary_df.loc["Age", "Entered Value"])))
    if "Gender" in summary_df.index and pd.notna(summary_df.loc["Gender", "Entered Value"]):
        summary_df.loc["Gender", "Entered Value"] = "Male" if int(round(float(summary_df.loc["Gender", "Entered Value"]))) == 1 else "Female"
    st.dataframe(summary_df)