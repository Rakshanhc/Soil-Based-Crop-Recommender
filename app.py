
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Soil-Based Crop Recommender",
    page_icon="🌱",
    layout="wide"
)

# --------------------------------
# SAMPLE TRAINING DATA
# Educational synthetic dataset
# --------------------------------

@st.cache_resource
def train_model():

    np.random.seed(42)

    crop_profiles = {
        "Rice": [80, 45, 40, 25, 82, 6.2, 200],
        "Maize": [75, 50, 30, 25, 65, 6.5, 85],
        "Chickpea": [40, 65, 25, 20, 45, 7.0, 65],
        "Kidney Beans": [20, 65, 20, 20, 65, 6.0, 100],
        "Pigeon Peas": [30, 65, 30, 27, 55, 6.5, 90],
        "Cotton": [120, 45, 20, 28, 55, 7.0, 80],
        "Coffee": [100, 30, 30, 23, 80, 6.0, 180]
    }

    rows = []

    for crop, values in crop_profiles.items():
        for _ in range(100):
            sample = [
                np.random.normal(values[0], 10),
                np.random.normal(values[1], 8),
                np.random.normal(values[2], 7),
                np.random.normal(values[3], 2),
                np.random.normal(values[4], 7),
                np.random.normal(values[5], 0.3),
                np.random.normal(values[6], 15)
            ]

            rows.append(sample + [crop])

    columns = [
        "Nitrogen", "Phosphorus", "Potassium",
        "Temperature", "Humidity", "pH",
        "Rainfall", "Crop"
    ]

    data = pd.DataFrame(rows, columns=columns)

    X = data.drop("Crop", axis=1)
    y = data["Crop"]

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42
    )

    model.fit(X, y)

    return model, X.columns


model, features = train_model()

# --------------------------------
# APPLICATION INTERFACE
# --------------------------------

st.title("🌱 Soil-Based Crop Recommender")

st.write(
    "Find suitable crops based on soil nutrients "
    "and environmental conditions using Machine Learning."
)

st.info(
    "Enter the soil and climate details below "
    "to get crop predictions."
)

st.subheader("Enter Soil and Environmental Details")

col1, col2 = st.columns(2)

with col1:
    nitrogen = st.number_input(
        "Nitrogen (N)", 0.0, 200.0, 80.0
    )

    phosphorus = st.number_input(
        "Phosphorus (P)", 0.0, 150.0, 40.0
    )

    potassium = st.number_input(
        "Potassium (K)", 0.0, 200.0, 40.0
    )

    temperature = st.number_input(
        "Temperature (°C)", 0.0, 50.0, 25.0
    )

with col2:
    humidity = st.number_input(
        "Humidity (%)", 0.0, 100.0, 65.0
    )

    ph = st.number_input(
        "Soil pH", 0.0, 14.0, 6.5
    )

    rainfall = st.number_input(
        "Rainfall (mm)", 0.0, 500.0, 100.0
    )

# --------------------------------
# PREDICTION
# --------------------------------

if st.button("🌾 Recommend Suitable Crop"):

    input_data = pd.DataFrame(
        [[nitrogen, phosphorus, potassium,
          temperature, humidity, ph, rainfall]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    results = pd.DataFrame({
        "Crop": model.classes_,
        "Score": probabilities
    })

    results = results.sort_values(
        by="Score", ascending=False
    ).head(3)

    st.success(f"Recommended Crop: {prediction}")

    st.subheader("Top 3 Crop Predictions")

    st.dataframe(
        results.assign(
            Score=(results["Score"] * 100).round(2)
        ).rename(columns={"Score": "Model Score (%)"}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Crop Prediction Chart")

    chart_data = results.set_index("Crop")
    st.bar_chart(chart_data["Score"])

    st.subheader("Soil Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance", ascending=False
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.caption(
        "Prediction scores are model outputs, not "
        "guaranteed probabilities of crop success."
    )

st.divider()

st.caption(
    "Academic demonstration project | "
    "Built using Python, Streamlit and Scikit-learn."
)

st.warning(
    "This project uses synthetic educational training data. "
    "Its predictions are not validated agricultural advice. "
    "Consult local agricultural experts before selecting crops."
)
