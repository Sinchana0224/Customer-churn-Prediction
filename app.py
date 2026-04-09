import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from src.preprocess import preprocess

# Load assets
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")
columns = joblib.load("model/columns.pkl")
features, importance = joblib.load("model/importance.pkl")

# Page config
st.set_page_config(page_title="Churn Predictor", layout="wide")

# 🎨 Custom styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

h1 {
    font-size: 42px;
    color: #4CAF50;
}

h2, h3 {
    font-size: 24px;
    color: #00ADB5;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Predict customer churn using Machine Learning")

# Layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Info")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

with col2:
    st.subheader("📞 Services")
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

with col3:
    st.subheader("💳 Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

st.markdown("### 📺 Additional Services")

col4, col5 = st.columns(2)

with col4:
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

with col5:
    tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

tenure = st.slider("📅 Tenure (months)", 0, 72, 12)

# Create input
input_dict = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_backup,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}

input_df = pd.DataFrame([input_dict])

# Preprocess + align columns
input_df = preprocess(input_df)
input_df = input_df.reindex(columns=columns, fill_value=0)

# Scale
input_scaled = scaler.transform(input_df)

# Prediction
st.markdown("---")

if st.button("🚀 Predict Churn", use_container_width=True):
    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Prediction Result")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Churn Probability", f"{prob*100:.2f}%")

    with colB:
        st.progress(float(prob))

    if pred == 1:
        st.error("⚠️ Customer likely to CHURN")
    else:
        st.success("✅ Customer likely to STAY")

    # 📊 Feature Importance Graph
    st.subheader("📈 Feature Importance")

    fig, ax = plt.subplots()
    ax.barh(features, importance)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Features")

    st.pyplot(fig)
