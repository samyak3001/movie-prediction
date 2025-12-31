import streamlit as st
import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("🎬 Movie Genre Prediction")

text = st.text_area("Enter movie description")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter a description")
    else:
        vec = vectorizer.transform([text])
        result = model.predict(vec)[0]
        st.success(f"Predicted Genre: {result}")
