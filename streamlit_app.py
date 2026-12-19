import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")


@st.cache_resource
def load_bundle():
    bundle = joblib.load("group10_iris_model.joblib")
    return bundle["model"], bundle["scaler"]


model, scaler = load_bundle()
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

st.title("🌸 Iris Flower Classifier")
st.write("Enter the flower's measurements (in cm) to predict its species. Group 10 – KNN model(26RP01234 & 26RP02169).")

col1, col2 = st.columns(2)
sepal_length = col1.number_input("Sepal length (cm)", 0.1, 10.0, 5.8, 0.1)
sepal_width = col2.number_input("Sepal width (cm)", 0.1, 10.0, 3.0, 0.1)
petal_length = col1.number_input("Petal length (cm)", 0.1, 10.0, 4.3, 0.1)
petal_width = col2.number_input("Petal width (cm)", 0.1, 10.0, 1.3, 0.1)

if st.button("Predict", type="primary"):
    x = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], columns=FEATURES)
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    st.success(f"Predicted species: **{pred}**")

    proba = pd.Series(model.predict_proba(x_scaled)[0], index=model.classes_, name="Share of 3 nearest neighbours")
    st.bar_chart(proba)
