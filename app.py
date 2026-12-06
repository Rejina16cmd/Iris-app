import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Page Setup
st.set_page_config(page_title="Iris Flower App", page_icon="🌸")
st.title("🌸 Iris Flower App")
st.write("Welcome! Enter the flower measurements and I will predict the flower type! ✨")

# Data Load
iris = load_iris()
X = iris.data
y = iris.target
model = RandomForestClassifier()
model.fit(X, y)

# Sidebar - Input
st.sidebar.header("🌿 Enter Flower Measurements")

sepal_length = st.sidebar.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.sidebar.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.sidebar.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.sidebar.slider("Petal Width", 0.1, 2.5, 0.2)

st.write("### Your Inputs:")
st.write(f"Sepal: {sepal_length} x {sepal_width} | Petal: {petal_length} x {petal_width}")

# Predict Button
if st.button("🔮 Predict"):
    st.balloons()
    prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])
    flower = iris.target_names[prediction[0]]
    
    if flower == "setosa":
        st.success("🌸 This is a **Setosa** Flower!")
        st.write("A small and cute flower! Usually Pink / White in colour!")
    elif flower == "versicolor":
        st.success("🌷 This is a **Versicolor** Flower!")
        st.write("A beautiful purple colour flower!")
    else:
        st.success("🌺 This is a **Virginica** Flower!")
        st.write("A big royal flower! Looks amazing!")

st.markdown("---")
st.write("Made with ❤️")
