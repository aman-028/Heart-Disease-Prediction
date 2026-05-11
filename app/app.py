import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open('../models/heart_model.pkl', 'rb'))

# Load scaler
scaler = pickle.load(open('../models/scaler.pkl', 'rb'))

st.title("Heart Disease Prediction System")

st.write("Enter patient details below:")

# Inputs
age = st.number_input("Age", 1, 100)
sex = st.selectbox("Sex", [0, 1])
cp = st.number_input("Chest Pain Type", 0, 3)
trestbps = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
restecg = st.number_input("Rest ECG", 0, 2)
thalach = st.number_input("Maximum Heart Rate")
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak")
slope = st.number_input("Slope", 0, 2)
ca = st.number_input("Number of Major Vessels", 0, 4)
thal = st.number_input("Thal", 0, 3)

# Prediction button
if st.button("Predict"):

    input_data = np.array([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]])

    # Scale data
    input_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("High Chance of Heart Disease")
    else:
        st.success("Low Chance of Heart Disease")