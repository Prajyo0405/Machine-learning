import streamlit as st
import pickle
import pandas as pd

# Load model and scaler
@st.cache_resource
def load_model_and_scaler():
    with open(r"C:\Users\Admin\OneDrive\Gen AI & Python study material\Machine Learning\Supervised ML\Iris project\log_reg_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open(r"C:\Users\Admin\OneDrive\Gen AI & Python study material\Machine Learning\Supervised ML\Iris project\scaler.pkl", "rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    return model, scaler


# Preprocess input
def preprocess_input(input_data, scaler):
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    return input_scaled


# Prediction function
def predict_iris_species(input_data):
    model, scaler = load_model_and_scaler()

    input_scaled = preprocess_input(input_data, scaler)

    prediction = model.predict(input_scaled)

    species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    predicted_species = species_map[prediction[0]]

    return predicted_species


# Streamlit UI
st.title("🌸 Iris Flower Species Predictor")

st.write("Enter the measurements of the iris flower to predict its species.")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict Species"):

    input_data = {
        "sepal length (cm)": sepal_length,
        "sepal width (cm)": sepal_width,
        "petal length (cm)": petal_length,
        "petal width (cm)": petal_width
    }

    prediction = predict_iris_species(input_data)

    st.success(f"🌼 Predicted Iris Species: **{prediction}**")