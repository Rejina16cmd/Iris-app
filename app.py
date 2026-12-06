import streamlit as st
import joblib

# Page setup
st.set_page_config(page_title="Iris Flower App", page_icon="🌸")
st.title("🌸 Iris Flower Prediction App")
st.write("Sliders ah move panni, indha poo edha poo nu paaru!")

# Model load
model = joblib.load("iris_model.pkl")

# Sliders
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Predict Button
if st.button("Predict - Enna Poo? 🌸"):
    prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])[0]

    # Number ah irundha name ah maathu
    if prediction == 0 or prediction == "setosa":
        flower_name = "Setosa"
        emoji = "🌸"
        image = "https://upload.wikimedia.org/wikipedia/commons/5/56/Iris_setosa.jpg"
        desc = "Chinna poo, Purple / Blue colour la irukum."
    elif prediction == 1 or prediction == "versicolor":
        flower_name = "Versicolor"
        emoji = "🌺"
        image = "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor.jpg"
        desc = "Medium size poo, Blue / Purple colour la irukum."
    else:
        flower_name = "Virginica"
        emoji = "🌷"
        image = "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"
        desc = "Periya poo, Dark Purple colour la irukum."

    # Result kaatu
    st.success(f"Idhu **{flower_name}** Poo {emoji}")
    st.write(desc)
    st.image(image, caption=f"{flower_name} Flower {emoji}", width=400)
    st.balloons()
