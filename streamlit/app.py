import streamlit as st
import requests

st.title("🔍 Duplicate Question Detector")
st.write("Enter two sentences and the model will determine if they are duplicates")

question1 = st.text_input("Question 1")
question2 = st.text_input("Question 2")

if st.button("Check"):
    if question1 and question2:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"question1": question1, "question2": question2}
        )
        result = response.json()

        if result["is_duplicate"]:
            st.success(f"✅ Duplicate! Probability: {result['probability']:.2%}")
        else:
            st.error(f"❌ Not a duplicate. Probability: {result['probability']:.2%}")
    else:
        st.warning("Please enter both questions!")