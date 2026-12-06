import streamlit as st
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

st.title("🌸 Iris Flower Predictor - By Rejina")
st.write("Project 05 - Interactive ML Web App")

iris = load_iris()
model = DecisionTreeClassifier()
model.fit(iris.data, iris.target)

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

if st.button("Predict"):
    pred = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])
    st.success(f"Predicted: {iris.target_names[pred[0]]} 🌸")
    st.balloons()
