import streamlit as st
import joblib

# Page setup
st.set_page_config(page_title="Iris Flower App", page_icon="🌸")
st.title("🌸 Iris Flower Prediction App")
st.write("Move the sliders and find out which flower it is!")

# Load Model
model = joblib.load("iris_model.pkl")

# Sliders
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Predict Button
if st.button("Predict - Which Flower? 🌸"):
    prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])[0]

    # Convert number to flower name
    if prediction == 0 or prediction == "setosa":
        flower_name = "Setosa"
        emoji = "🌸"
        image = "https://upload.wikimedia.org/wikipedia/commons/5/56/Kosaciec_szczecinkowaty_Iris_setosa.jpg"
        desc = "Small flower, Purple / Blue in colour."
    elif prediction == 1 or prediction == "versicolor":
        flower_name = "Versicolor"
        emoji = "🌺"
        image = "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg"
        desc = "Medium size flower, Blue / Purple in colour."
    else:
        flower_name = "Virginica"
        emoji = "🌷"
        image = "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"
        desc = "Large flower, Dark Purple in colour."

    # Show Result
    st.success(f"This is a **{flower_name}** Flower {emoji}")
    st.write(desc)
    st.image(image, caption=f"{flower_name} Flower {emoji}", width=400)
    st.balloons()
