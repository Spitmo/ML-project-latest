import streamlit as st
import joblib
import re

# ---------------------------
# Load saved model & vectorizer
# ---------------------------
st.write("Loading saved model & vectorizer...")
vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("spam_model.pkl")

# ---------------------------
# Text normalization
# ---------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' URL ', s)  # URLs
    s = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' EMAIL ', s)  # Emails
    s = re.sub(r'₹|\$', ' CURRENCY ', s)  # Currency
    s = re.sub(r'\b\d+\b', ' NUMBER ', s)  # Numbers
    s = re.sub(r'\s+', ' ', s).strip()  # Extra spaces
    return s

# ---------------------------
# Prediction function with threshold
# ---------------------------
def check_text(text, custom_threshold=0.35):
    txt = normalize_text(text)
    vec = vectorizer.transform([txt])
    prob_spam = model.predict_proba(vec)[0][1]  # spam probability
    pred = int(prob_spam >= custom_threshold)   # threshold apply
    label = "SPAM" if pred == 1 else "Not spam"
    return label, prob_spam

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("📧 Spam Classifier")

user_input = st.text_area("Paste your message/email here:")

threshold = st.slider(
    "Set spam threshold (lower → catch more spam, higher → strict)",
    0.1, 0.9, 0.35, 0.05
)

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        label, prob = check_text(user_input, custom_threshold=threshold)
        st.write(f"**Prediction:** {label}")
        st.write(f"**Spam probability:** {prob:.2%} (threshold = {threshold})")
