import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "energydata_complete.csv"
MODEL_PATH = BASE_DIR / "model" / "ann_energy_model.keras"
SCALER_PATH = BASE_DIR / "model" / "scalers.pkl"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Energy AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0e1424;
}

[data-testid="stSidebar"] {
    background-color: #172238;
}

.metric-card {
    background-color: #202e45;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}

h1 {
    color: #55c7ff;
}

h2, h3 {
    color: #ffffff;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(MODEL_PATH)

    scalers = joblib.load(SCALER_PATH)

    data = pd.read_csv(DATA_PATH)

    data = data.drop_duplicates()
    data = data.dropna()

    data["date"] = pd.to_datetime(data["date"])

    data["hour"] = data["date"].dt.hour
    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["weekday"] = data["date"].dt.dayofweek

    model_data = data.drop(columns=["date"])

    return model, scalers, data, model_data


# ==========================================
# RESOURCE LOADING WITH ERROR HANDLING
# ==========================================

try:

    model, scalers, data, model_data = load_resources()

except Exception as e:

    st.error("Unable to load project resources.")

    st.exception(e)

    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("⚡ Smart Energy AI")

st.sidebar.markdown("---")

st.sidebar.success("ANN Model Loaded Successfully!")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Energy Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info("""
Smart Home Energy
Consumption Prediction

Developed using:

Python
TensorFlow
ANN
Streamlit
""")

st.sidebar.caption("College Project | 2026")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("⚡ Smart Home Energy Prediction System")

    st.subheader(
        "Artificial Neural Network Based Energy Forecasting"
    )

    st.write(
        "An intelligent system that predicts household "
        "appliance electricity consumption using "
        "Artificial Intelligence and Deep Learning."
    )

    st.divider()

    # Dashboard statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset Records",
        f"{len(data):,}"
    )

    col2.metric(
        "ANN Hidden Layers",
        "3"
    )

    col3.metric(
        "Input Features",
        len(scalers["feature_names"])
    )

    col4.metric(
        "Algorithm",
        "ANN"
    )

    st.divider()

    # Consumption statistics

    st.subheader("📊 Electricity Consumption Statistics")

    stat1, stat2, stat3 = st.columns(3)

    stat1.metric(
        "Average Consumption",
        f"{data['Appliances'].mean():.2f} Wh"
    )

    stat2.metric(
        "Maximum Consumption",
        f"{data['Appliances'].max():.2f} Wh"
    )

    stat3.metric(
        "Minimum Consumption",
        f"{data['Appliances'].min():.2f} Wh"
    )

    st.divider()

    # Electricity consumption graph

    st.subheader("📈 Electricity Consumption Overview")

    st.write(
        "Historical household appliance electricity consumption."
    )

    chart_data = data[["date", "Appliances"]].copy()

    chart_data = chart_data.set_index("date")

    chart_data = chart_data.head(500)

    st.line_chart(
        chart_data,
        y="Appliances",
        use_container_width=True
    )

    st.success("ANN Model Loaded Successfully!")


# ==========================================
# ENERGY PREDICTION
# ==========================================

elif page == "Energy Prediction":

    st.title("⚡ Energy Consumption Prediction")

    st.write(
        "Enter environmental readings to predict "
        "household appliance energy consumption."
    )

    feature_names = scalers["feature_names"]

    input_values = {}

    st.subheader("Enter Input Parameters")

    cols = st.columns(2)

    for i, feature in enumerate(feature_names):

        minimum = float(model_data[feature].min())

        maximum = float(model_data[feature].max())

        default = float(model_data[feature].median())

        if minimum == maximum:

            maximum = minimum + 1

        with cols[i % 2]:

            input_values[feature] = st.number_input(
                feature,
                min_value=minimum,
                max_value=maximum,
                value=default,
                key=feature
            )

    st.divider()

    if st.button(
        "PREDICT ENERGY CONSUMPTION",
        type="primary",
        use_container_width=True
    ):

        try:

            input_df = pd.DataFrame(
                [input_values],
                columns=feature_names
            )

            scaled_input = scalers["x_scaler"].transform(
                input_df
            )

            prediction = model.predict(
                scaled_input,
                verbose=0
            )

            result = scalers["y_scaler"].inverse_transform(
                prediction
            )[0][0]

            st.success("Prediction Generated Successfully!")

            st.metric(
                "Predicted Appliance Energy",
                f"{result:.2f} Wh"
            )

            st.balloons()

        except Exception as e:

            st.error("Prediction failed.")

            st.exception(e)


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("📘 About Our Project")

    st.subheader(
        "Smart Home Energy Consumption Prediction"
    )

    st.write("""
    This project predicts household appliance energy
    consumption using Artificial Neural Networks.

    The system uses historical household energy data
    and environmental parameters to generate predictions.
    """)

    st.divider()

    st.subheader("💻 Technologies Used")

    st.markdown("""
    - Python
    - TensorFlow
    - Keras
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    """)

    st.divider()

    st.subheader("🧠 Machine Learning Techniques")

    st.markdown("""
    - Artificial Neural Network (ANN)
    - Backpropagation Algorithm
    - ReLU Activation Function
    - Adam Optimizer
    - MinMax Normalization
    - Early Stopping
    """)

    st.divider()

    st.subheader("📊 Model Evaluation Metrics")

    st.markdown("""
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - R2 Score
    """)

    st.divider()

    st.subheader("👨‍💻 Project Developer")

    st.write("Rohit")

    st.write(
        "Smart Home Energy Consumption Prediction System"
    )

    st.caption("College Project | 2026")