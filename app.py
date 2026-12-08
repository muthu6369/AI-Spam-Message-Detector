
import streamlit as st
import joblib
import json
import os
import pandas as pd

st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="wide"
)

st.title("📩 AI-Based Spam Message Detector")
st.write("Detect whether a message is Spam or Not Spam using Machine Learning.")

MODEL_PATH = "models/spam_model.pkl"
METRICS_PATH = "models/metrics.json"

if not os.path.exists(MODEL_PATH):
    st.warning("Model not found. Please train the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH, "r") as file:
    metrics = json.load(file)

st.subheader("🔍 Message Detection")

message = st.text_area(
    "Enter your message:",
    placeholder="Type your message here..."
)

if st.button("Check Message"):
    if message.strip():
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        if prediction == 1:
            st.error("⚠️ SPAM MESSAGE DETECTED!")
        else:
            st.success("✅ NOT SPAM (HAM)")

        st.write(
            f"Spam Probability: {probabilities[1] * 100:.2f}%"
        )
        st.write(
            f"Not Spam Probability: {probabilities[0] * 100:.2f}%"
        )
    else:
        st.warning("Please enter a message.")

st.divider()

st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
col2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
col3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
col4.metric("F1 Score", f"{metrics['f1_score'] * 100:.2f}%")

st.subheader("📈 Confusion Matrix")

matrix = pd.DataFrame(
    metrics["confusion_matrix"],
    index=["Actual Ham", "Actual Spam"],
    columns=["Predicted Ham", "Predicted Spam"]
)

st.dataframe(matrix)

st.caption("Built using Python, Scikit-learn and Streamlit.")
