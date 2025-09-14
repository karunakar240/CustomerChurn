import streamlit as st
import joblib


model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
le_gender = joblib.load("label_encoder_gender.pkl")
le_geo = joblib.load("label_encoder_geo.pkl")


st.set_page_config(page_title="Customer Churn Predictor", layout="centered")
st.title("🔍 Customer Churn Prediction App")


credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
geo = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100, value=35)
tenure = st.slider("Tenure (Years with Bank)", 0, 10, 3)
balance = st.number_input("Account Balance", value=50000.0)
num_of_products = st.slider("Number of Products", 1, 4, 1)
has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
salary = st.number_input("Estimated Salary", value=50000.0)


if st.button("Predict Churn"):
    try:
        
        gender_encoded = le_gender.transform([gender])[0]
        geo_encoded = le_geo.transform([geo])[0]
        has_cr_card_encoded = 1 if has_cr_card == "Yes" else 0
        is_active_encoded = 1 if is_active == "Yes" else 0

       
        features = [[
            credit_score, geo_encoded, gender_encoded, age, tenure,
            balance, num_of_products, has_cr_card_encoded, is_active_encoded, salary
        ]]

        
        scaled = scaler.transform(features)
        prediction = model.predict(scaled)[0]

        
        if prediction == 1:
            st.error("⚠️ Customer is likely to churn!")
        else:
            st.success("✅ Customer is likely to stay.")
    except Exception as e:
        st.error(f"Error during prediction: {e}")
