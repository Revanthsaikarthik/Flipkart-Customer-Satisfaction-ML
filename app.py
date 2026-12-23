"""Simple Streamlit interface for predicting customer CSAT."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.preprocessing import build_features

st.set_page_config(page_title="Flipkart Customer Satisfaction", page_icon="🛍️", layout="centered")
st.title("Flipkart Customer Service Satisfaction")
st.caption("CSAT classification demo — trained on the supplied customer-support dataset.")
model_path = Path("models/best_model.joblib")
if not model_path.exists():
    st.warning("Model not found. Run `python src/train.py` after placing the dataset in data/raw/.")
    st.stop()
model = joblib.load(model_path)

with st.form("prediction_form"):
    channel = st.selectbox("Support channel", ["Inbound", "Outcall", "Email", "Chat", "Social Media", "Unknown"])
    category = st.text_input("Issue category", "Order Related")
    subcategory = st.text_input("Issue sub-category", "Order status enquiry")
    product = st.text_input("Product category", "Unknown")
    tenure = st.selectbox("Agent tenure", ["0-30", "31-60", "61-90", ">90", "On Job Training", "Unknown"])
    shift = st.selectbox("Agent shift", ["Morning", "Afternoon", "Evening", "Night", "Unknown"])
    item_price = st.number_input("Item price", min_value=0.0, value=0.0)
    response_minutes = st.number_input("Response time (minutes)", min_value=0.0, value=15.0)
    handling = st.number_input("Connected handling time (minutes)", min_value=0.0, value=0.0)
    remarks = st.text_area("Customer remarks", "")
    submitted = st.form_submit_button("Predict CSAT")
if submitted:
    sample = pd.DataFrame([{
        "channel_name":channel, "category":category, "Sub-category":subcategory,
        "Product_category":product, "Tenure Bucket":tenure, "Agent Shift":shift,
        "Item_price":item_price if item_price else None,
        "response_minutes":response_minutes, "connected_handling_time":handling if handling else None,
        "customer_remarks":remarks
    }])
    prediction = int(model.predict(sample)[0])
    st.success(f"Predicted CSAT score: {prediction} / 5")
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample)[0]
        st.write("Class probabilities")
        st.bar_chart(pd.DataFrame({"Probability":probs}, index=[str(c) for c in model.classes_]))
    st.info("Use predictions to prioritize service improvements; do not treat a score as a definitive judgment about an individual customer or agent.")
