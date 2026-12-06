import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Iris Flower App", page_icon="🌸")

st.title("🌸 Iris Flower App")
st.write("Adjust the sliders and predict the flower species!")

# Load Data
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Model Loading with Joblib / Pickle
# If model file exists, load it. Otherwise train and save it.
MODEL_FILE = "iris_model.pkl"

if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
else:
    model = RandomForestClassifier()
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)

# Sliders
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Prediction
if st.button("Predict Flower"):
    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(input_data)[0]
    species = iris.target_names[prediction]
    st.success(f"This is a {species.capitalize()} Flower!")
    st.balloons()

st.write("---")
st.write("Built with Streamlit, Scikit-Learn and Joblib")
