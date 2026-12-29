
import streamlit as st
import plotly.express as px
import pandas as pd
import os
from pathlib import Path
from xgboost import XGBClassifier

# Page configuration
st.set_page_config(
    page_title="Adaptive IDS Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "notebooks" / "models"
    / "xgb_lightweight_75_model.json"
)
DATA_PATH = (
    BASE_DIR / "deployment_data"
    / "CICIDS2017-deployment.parquet"
)

# Load trained model
@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    return model

model = load_model()

# Retrieve exact model feature order
FEATURES = model.get_booster().feature_names
# Load CICIDS2017 dataset
@st.cache_data
def load_dataset():
    df = pd.read_parquet(DATA_PATH)

    # Keep only the exact 63 model features and target label
    df = df[FEATURES + ["Label"]]

    return df

df = load_dataset()

st.sidebar.success("75-Estimator Model Loaded")
st.sidebar.success("Dataset Loaded Successfully")
st.sidebar.caption(f"Records: {len(df):,}")
st.sidebar.caption(f"Features: {len(FEATURES)}")

# Custom styling
st.markdown("""
<style>

/* Main dashboard background */
.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

/* Main headings */
h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 700;
}

/* Description text */
p, label {
    color: #cbd5e1;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

/* Sidebar title */
section[data-testid="stSidebar"] h1 {
    color: #60a5fa !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #2d405c;
    padding: 20px;
    border-radius: 12px;
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #60a5fa;
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: none;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)
# Sidebar
st.sidebar.title("🛡️ Adaptive IDS")
st.sidebar.caption("Intrusion Detection System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Traffic Monitoring",
        "Intrusion Detection",
        "Adaptive Learning",
        "Model Performance",
        "Alert Logs"
    ]
)

# Dashboard header
st.title("🛡️ Adaptive Intrusion Detection System")
st.caption("A Lightweight Adaptive IDS for Network Traffic Monitoring")
st.divider()

# Overview page
if page == "Overview":

    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", "10,000")
    col2.metric("Detected Attacks", "1,541")
    col3.metric("Detection Accuracy", "99.78%")
    col4.metric("System Status", "Ready")

    st.divider()

    st.subheader("Traffic Distribution")

    traffic_data = pd.DataFrame({
        "Traffic Type": ["Benign Traffic", "Attack Traffic"],
        "Records": [8459, 1541]
    })

    fig = px.pie(
        traffic_data,
        names="Traffic Type",
        values="Records",
        hole=0.55,
        title="Benign vs Attack Traffic"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Dashboard currently displays recorded CICIDS2017 "
        "traffic simulation results, not live network traffic."
    )

elif page == "Traffic Monitoring":

    st.subheader("📊 Network Traffic Monitoring")

    st.write(
        "Analyze the distribution and volume of traffic "
        "from the records processed by the IDS."
    )

    if "prediction_results" in st.session_state:

        results = st.session_state["prediction_results"]

        # Calculate traffic statistics
        total_records = len(results)
        benign_count = (results["Prediction"] == "Benign").sum()
        attack_count = (results["Prediction"] == "Attack").sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Traffic Records", f"{total_records:,}")
        col2.metric("Benign Traffic", f"{benign_count:,}")
        col3.metric("Malicious Traffic", f"{attack_count:,}")

        st.divider()

        # Traffic distribution
        st.subheader("Benign vs Malicious Traffic")

        traffic_data = pd.DataFrame({
            "Traffic Type": ["Benign", "Attack"],
            "Records": [benign_count, attack_count]
        })

        fig = px.pie(
            traffic_data,
            names="Traffic Type",
            values="Records",
            hole=0.5
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        # Traffic volume
        st.subheader("Traffic Volume")

        volume_data = pd.DataFrame({
            "Traffic Type": ["Benign", "Attack"],
            "Records": [benign_count, attack_count]
        })

        fig = px.bar(
            volume_data,
            x="Traffic Type",
            y="Records",
            text="Records",
            title="Analyzed Traffic Volume"
        )

        st.plotly_chart(fig, width="stretch")

    else:
        st.info(
            "No traffic analysis available yet. "
            "Go to Intrusion Detection and run an analysis first."
        )

elif page == "Intrusion Detection":

    st.subheader("Intrusion Detection")
    st.write("Run the trained XGBoost model on recorded CICIDS2017 network traffic.")

    sample_size = st.slider(
        "Select number of traffic records",
        min_value=100,
        max_value=10000,
        value=1000,
        step=100
    )

    if st.button("Run Intrusion Detection", type="primary"):

        with st.spinner("Analyzing network traffic..."):

            # Select sample records
            sample_data = df.sample(
                n=sample_size,
                random_state=42
            )

            X_sample = sample_data[FEATURES]

            # Model predictions
            predictions = model.predict(X_sample)

            # Convert predictions to DataFrame
            results = sample_data.copy()
            results["Predicted Class"] = predictions

            # Identify benign and malicious traffic
            results["Prediction"] = results["Predicted Class"].apply(
                lambda x: "Benign" if x == 0 else "Attack"
            )
            # Save results so they remain available across dashboard pages
            st.session_state["prediction_results"] = results.copy()
            total_records = len(results)
            attack_count = (results["Prediction"] == "Attack").sum()
            benign_count = (results["Prediction"] == "Benign").sum()

        # Display results
        st.success("Traffic analysis completed!")

        col1, col2, col3 = st.columns(3)

        col1.metric("Analyzed Records", f"{total_records:,}")
        col2.metric("Detected Attacks", f"{attack_count:,}")
        col3.metric("Benign Traffic", f"{benign_count:,}")

        st.divider()

        st.subheader("Prediction Distribution")

        prediction_data = pd.DataFrame({
            "Traffic Type": ["Benign", "Attack"],
            "Records": [benign_count, attack_count]
        })

        fig = px.pie(
            prediction_data,
            names="Traffic Type",
            values="Records",
            hole=0.5
        )

        st.plotly_chart(fig, width="stretch")

        st.subheader("Traffic Prediction Results")

        st.dataframe(
            results[["Label", "Predicted Class", "Prediction"]].head(100),
            width="stretch"
        )

elif page == "Adaptive Learning":

    st.subheader("🧠 Adaptive Learning & Drift Detection")

    st.write(
        "Monitor changes in network traffic patterns "
        "and assess whether model reassessment is required."
    )

    st.divider()

    # Current model status
    st.subheader("Current Model Status")

    col1, col2 = st.columns(2)

    col1.metric("Deployment Model", "XGBoost")
    col2.metric("Estimators", "75")

    st.success("Lightweight model is active.")

    st.divider()

    # Drift detection information
    st.subheader("Traffic Drift Detection")

    st.info(
        "The drift detection experiment compares reference traffic "
        "with incoming traffic using statistical distribution tests."
    )

    col1, col2 = st.columns(2)

    col1.metric("Drift Detection Method", "KS Test")
    col2.metric("Drift Status", "Experimental")

    st.warning(
        "Synthetic traffic drift was detected during testing. "
        "The system recommends model reassessment when significant "
        "distribution changes occur."
    )

    st.divider()

    # Adaptive model evaluation
    st.subheader("Adaptive Model Evaluation")

    comparison = pd.DataFrame({
        "Model": ["Baseline Model", "Adaptive Model"],
        "Accuracy": [99.79, 98.92],
        "Macro F1 Score": [87.46, 69.40]
    })

    st.dataframe(comparison, width="stretch")

    st.caption(
        "The adaptive candidate was evaluated experimentally "
        "but was not promoted because its performance was lower "
        "than the baseline model."
    )

    st.error(
        "Automatic model replacement is disabled. "
        "The deployed 75-estimator model remains unchanged."
    )

elif page == "Model Performance":

    st.subheader("📈 Model Performance Evaluation")

    st.write(
        "Comparison of the baseline XGBoost model "
        "and the optimized lightweight model."
    )

    st.divider()

    # Model performance metrics
    performance_data = pd.DataFrame({
        "Model": ["Baseline XGBoost", "Lightweight XGBoost"],
        "Accuracy": [99.7873, 99.7793],
        "Macro F1 Score": [87.4592, 87.4423]
    })

    st.subheader("Classification Performance")

    fig = px.bar(
        performance_data,
        x="Model",
        y=["Accuracy", "Macro F1 Score"],
        barmode="group",
        title="Accuracy and Macro F1 Comparison",
        labels={"value": "Score (%)", "variable": "Metric"}
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(performance_data, width="stretch")

    st.divider()

    # Model size comparison
    st.subheader("Model Size Comparison")

    size_data = pd.DataFrame({
        "Model": ["Baseline XGBoost", "Lightweight XGBoost"],
        "Size (MB)": [2.802, 2.232]
    })

    fig = px.bar(
        size_data,
        x="Model",
        y="Size (MB)",
        text="Size (MB)",
        title="Model Storage Requirements"
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # Inference time comparison
    st.subheader("Inference Time Comparison")

    inference_data = pd.DataFrame({
        "Model": ["Baseline XGBoost", "Lightweight XGBoost"],
        "Inference Time (seconds)": [55.96, 43.98]
    })

    fig = px.bar(
        inference_data,
        x="Model",
        y="Inference Time (seconds)",
        text="Inference Time (seconds)",
        title="Average Batch Inference Time"
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # Throughput comparison
    st.subheader("Throughput Comparison")

    throughput_data = pd.DataFrame({
        "Model": ["Baseline XGBoost", "Lightweight XGBoost"],
        "Throughput (records/sec)": [17860.95, 22727.5]
    })

    fig = px.bar(
        throughput_data,
        x="Model",
        y="Throughput (records/sec)",
        text="Throughput (records/sec)",
        title="Model Processing Throughput"
    )

    st.plotly_chart(fig, width="stretch")

    st.success(
        "The lightweight model is approximately 20.35% smaller "
        "and provides higher throughput in the recorded benchmark."
    )

elif page == "Alert Logs":

    st.subheader("🚨 Intrusion Alert Logs")
    st.write("Records classified as attacks by the XGBoost model.")

    if "prediction_results" in st.session_state:

        results = st.session_state["prediction_results"]

        # Filter only predicted attacks
        alerts = results[results["Prediction"] == "Attack"]

        col1, col2 = st.columns(2)

        col1.metric("Total Alerts", f"{len(alerts):,}")
        col2.metric(
            "Alert Percentage",
            f"{len(alerts) / len(results) * 100:.2f}%"
        )

        st.divider()

        if not alerts.empty:

            st.subheader("Detected Attack Records")

            st.dataframe(
                alerts[
                    ["Label", "Predicted Class", "Prediction"]
                ],
                width="stretch"
            )

            csv = alerts.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Alert Logs (CSV)",
                data=csv,
                file_name="intrusion_alert_logs.csv",
                mime="text/csv"
            )

        else:
            st.success("No attacks detected in the analyzed sample.")

    else:
        st.info(
            "No prediction results available. "
            "Run Intrusion Detection first."
        )