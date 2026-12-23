from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_model.joblib"

st.set_page_config(page_title="Spam Detection System", page_icon="🛡️", layout="centered")
st.title("🛡️ SMS & Email Spam Detection")
st.write("A simple Machine Learning project using TF-IDF and Naive Bayes.")

if not MODEL_PATH.exists():
    st.warning("Model file is not available yet. First run `python train_model.py` in the project terminal.")
    st.stop()

model = joblib.load(MODEL_PATH)

message_type = st.selectbox("Select message type", ["SMS", "Email"])
message = st.text_area(
    f"Paste your {message_type} text here",
    height=180,
    placeholder="Example: Congratulations! You have won a prize. Click the link..."
)

if st.button("Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.error("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        spam_probability = float(probabilities[classes.index("spam")]) if "spam" in classes else 0.0

        if prediction == "spam":
            st.error("🚨 This message looks like SPAM.")
        else:
            st.success("✅ This message looks like NOT SPAM (HAM).")

        st.metric("Estimated spam probability", f"{spam_probability * 100:.1f}%")
        st.progress(spam_probability)
        st.caption("Prediction is an estimate from the trained model, not a guarantee. Avoid clicking suspicious links.")
