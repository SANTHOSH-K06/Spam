import streamlit as st
import pickle
import os

# Page config (must be first Streamlit command)
st.set_page_config(page_title="Spam", layout="centered")

@st.cache_resource
def load_objects():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(base_dir, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)

    with open(os.path.join(base_dir, "spam.pkl"), "rb") as f:
        model = pickle.load(f)

    return vectorizer, model


vectorizer, model = load_objects()

st.title("📩 Spam Message Checker")

email_input = st.text_input("Enter the message")

if st.button("Predict"):
    if email_input.strip() == "":
        st.warning("Please enter a message")
    else:
        try:
            email_vector = vectorizer.transform([email_input])
            prediction = model.predict(email_vector)[0]

            if prediction == 1:
                st.error("🚨 This is SPAM")
            else:
                st.success("✅ This is NOT Spam")

        except Exception as e:
            st.error(f"Error during prediction: {e}")