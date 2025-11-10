import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model
model = joblib.load("cancer_prediction.pkl")

st.title("Cancer Prediction App")
st.write("Predict the estimated cancer possibility based on basic features.")


# Sidebar inputs
st.sidebar.header("Input Features")

def user_input():
    # Mean features
    st.sidebar.markdown("### Mean Values")
    mean_radius = st.sidebar.number_input("Mean Radius", 0.0, 50.0, 14.0)
    mean_texture = st.sidebar.number_input("Mean Texture", 0.0, 50.0, 19.0)
    mean_perimeter = st.sidebar.number_input("Mean Perimeter", 0.0, 200.0, 90.0)
    mean_area = st.sidebar.number_input("Mean Area", 0.0, 3000.0, 600.0)
    mean_smoothness = st.sidebar.number_input("Mean Smoothness", 0.0, 1.0, 0.1)
    mean_compactness = st.sidebar.number_input("Mean Compactness", 0.0, 1.0, 0.2)
    mean_concavity = st.sidebar.number_input("Mean Concavity", 0.0, 1.0, 0.3)
    mean_concave_points = st.sidebar.number_input("Mean Concave Points", 0.0, 1.0, 0.15)
    mean_symmetry = st.sidebar.number_input("Mean Symmetry", 0.0, 1.0, 0.25)
    mean_fractal_dimension = st.sidebar.number_input("Mean Fractal Dimension", 0.0, 1.0, 0.06)

    # Standard Error features
    st.sidebar.markdown("### Standard Error Values")
    radius_se = st.sidebar.number_input("Radius SE", 0.0, 5.0, 0.4)
    texture_se = st.sidebar.number_input("Texture SE", 0.0, 5.0, 1.2)
    perimeter_se = st.sidebar.number_input("Perimeter SE", 0.0, 30.0, 3.0)
    area_se = st.sidebar.number_input("Area SE", 0.0, 500.0, 40.0)
    smoothness_se = st.sidebar.number_input("Smoothness SE", 0.0, 0.1, 0.007)
    compactness_se = st.sidebar.number_input("Compactness SE", 0.0, 0.5, 0.03)
    concavity_se = st.sidebar.number_input("Concavity SE", 0.0, 0.5, 0.03)
    concave_points_se = st.sidebar.number_input("Concave Points SE", 0.0, 0.1, 0.01)
    symmetry_se = st.sidebar.number_input("Symmetry SE", 0.0, 0.2, 0.02)
    fractal_dimension_se = st.sidebar.number_input("Fractal Dimension SE", 0.0, 0.1, 0.003)

    # Worst features
    st.sidebar.markdown("### Worst Values")
    radius_worst = st.sidebar.number_input("Worst Radius", 0.0, 50.0, 17.0)
    texture_worst = st.sidebar.number_input("Worst Texture", 0.0, 50.0, 25.0)
    perimeter_worst = st.sidebar.number_input("Worst Perimeter", 0.0, 250.0, 110.0)
    area_worst = st.sidebar.number_input("Worst Area", 0.0, 4000.0, 900.0)
    smoothness_worst = st.sidebar.number_input("Worst Smoothness", 0.0, 0.3, 0.13)
    compactness_worst = st.sidebar.number_input("Worst Compactness", 0.0, 1.0, 0.3)
    concavity_worst = st.sidebar.number_input("Worst Concavity", 0.0, 1.0, 0.4)
    concave_points_worst = st.sidebar.number_input("Worst Concave Points", 0.0, 1.0, 0.18)
    symmetry_worst = st.sidebar.number_input("Worst Symmetry", 0.0, 0.6, 0.3)
    fractal_dimension_worst = st.sidebar.number_input("Worst Fractal Dimension", 0.0, 0.2, 0.09)

    data = {
        "mean_radius": mean_radius,
        "mean_texture": mean_texture,
        "mean_perimeter": mean_perimeter,
        "mean_area": mean_area,
        "mean_smoothness": mean_smoothness,
        "mean_compactness": mean_compactness,
        "mean_concavity": mean_concavity,
        "mean_concave_points": mean_concave_points,
        "mean_symmetry": mean_symmetry,
        "mean_fractal_dimension": mean_fractal_dimension,
        "radius_se": radius_se,
        "texture_se": texture_se,
        "perimeter_se": perimeter_se,
        "area_se": area_se,
        "smoothness_se": smoothness_se,
        "compactness_se": compactness_se,
        "concavity_se": concavity_se,
        "concave_points_se": concave_points_se,
        "symmetry_se": symmetry_se,
        "fractal_dimension_se": fractal_dimension_se,
        "radius_worst": radius_worst,
        "texture_worst": texture_worst,
        "perimeter_worst": perimeter_worst,
        "area_worst": area_worst,
        "smoothness_worst": smoothness_worst,
        "compactness_worst": compactness_worst,
        "concavity_worst": concavity_worst,
        "concave_points_worst": concave_points_worst,
        "symmetry_worst": symmetry_worst,
        "fractal_dimension_worst": fractal_dimension_worst
    }
    features = np.array(list(data.values())).reshape(1, -1)
    return features

input_def = user_input()

st.subheader("User Input Parameters")
st.write(input_def)

# Prediction

def predict(model,data):
    prediction = model.predict(data)[0]
    return prediction

# Submit Button
st.subheader("Cancer possibility Risk:")

if st.button("Predict"):
    prediction = predict(model, input_def)
    # The prediction is a single binary value (0 or 1) representing the diagnosis.
    # We should map this to 'Benign' or 'Malignant' for clarity.
    diagnosis_map = {0: 'Benign', 1: 'Malignant'}
    prediction_text = diagnosis_map[prediction]
    st.success(f'The predicted diagnosis is: {prediction_text}')

# Optional - Explanation
st.markdown(
    """
    **Note:** This model is trained on a breast cancer dataset. The prediction indicates the likelihood of a tumor being benign (0) or malignant (1).
    For real-world applications, consult with medical professionals and use comprehensive diagnostic tools.
    """
)