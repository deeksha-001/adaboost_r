import streamlit as st
import pandas as pd
import joblib

model = joblib.load(
    "models/adaboost_regressor.pkl"
)

training_columns = joblib.load(
    "models/training_columns.pkl"
)

st.set_page_config(
    page_title="California Housing Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California Housing Price Prediction")

st.markdown(
    "Predict housing prices using AdaBoost Regressor"
)

st.divider()

col1, col2 = st.columns(2)

with col1:

    MedInc = st.slider(
        "Median Income",
        0.0,
        20.0,
        5.0
    )

    HouseAge = st.slider(
        "House Age",
        1.0,
        60.0,
        20.0
    )

    AveRooms = st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0
    )

    AveBedrms = st.slider(
        "Average Bedrooms",
        1.0,
        10.0,
        2.0
    )

with col2:

    Population = st.slider(
        "Population",
        1.0,
        40000.0,
        1000.0
    )

    AveOccup = st.slider(
        "Average Occupancy",
        1.0,
        20.0,
        3.0
    )

    Latitude = st.slider(
        "Latitude",
        32.0,
        42.0,
        35.0
    )

    Longitude = st.slider(
        "Longitude",
        -125.0,
        -114.0,
        -120.0
    )

input_data = {
    "MedInc": MedInc,
    "HouseAge": HouseAge,
    "AveRooms": AveRooms,
    "AveBedrms": AveBedrms,
    "Population": Population,
    "AveOccup": AveOccup,
    "Latitude": Latitude,
    "Longitude": Longitude
}

input_df = pd.DataFrame([input_data])

input_df = input_df[training_columns]

if st.button("Predict House Price"):

    prediction = model.predict(input_df)

    st.success(
        f"Predicted House Price: ${prediction[0]*100000:,.2f}"
    )