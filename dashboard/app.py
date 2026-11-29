
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from huggingface_hub import hf_hub_download
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

st.set_page_config(
    page_title="NASA Spacecraft Anomaly Detection",
    page_icon="🚀",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent
WINDOW_SIZE = 50


@st.cache_data
def load_data():
    test_raw = np.load(
        BASE_DIR / "data/processed/test_raw_values.npy"
    ).flatten()

    timesteps = np.load(
        BASE_DIR / "data/processed/test_timesteps.npy"
    ).flatten()

    lstm_errors = np.load(
        BASE_DIR / "outputs/results/lstm_reconstruction_errors.npy"
    ).flatten()

    lstm_val_errors = np.load(
        BASE_DIR / "outputs/results/validation_reconstruction_errors.npy"
    ).flatten()

    isolation_scores = np.load(
        BASE_DIR / "outputs/results/isolation_forest_scores.npy"
    ).flatten()

    isolation_val_scores = np.load(
        BASE_DIR / "outputs/results/isolation_forest_validation_scores.npy"
    ).flatten()

    csv_path = hf_hub_download(
        repo_id="appleparan/telemanom",
        filename="labeled_anomalies.csv",
        repo_type="dataset",
    )

    df = pd.read_csv(csv_path)
    row = df[df["chan_id"] == "P-1"].iloc[0]
    anomaly_ranges = ast.literal_eval(row["anomaly_sequences"])

    expected_length = len(timesteps) - WINDOW_SIZE + 1

    if len(test_raw) != len(timesteps):
        raise ValueError("Telemetry and timestep lengths do not match.")

    if len(lstm_errors) != expected_length:
        raise ValueError("LSTM test score length is incorrect.")

    if len(isolation_scores) != expected_length:
        raise ValueError("Isolation Forest test score length is incorrect.")

    if len(lstm_val_errors) == 0 or len(isolation_val_scores) == 0:
        raise ValueError("Validation scores are empty.")

    labels = np.zeros(len(timesteps), dtype=int)

    for start, end in anomaly_ranges:
        labels[(timesteps >= start) & (timesteps <= end)] = 1

    window_timesteps = timesteps[WINDOW_SIZE - 1:]
    window_values = test_raw[WINDOW_SIZE - 1:]
    window_labels = labels[WINDOW_SIZE - 1:]

    return (
        test_raw,
        timesteps,
        anomaly_ranges,
        lstm_errors,
        lstm_val_errors,
        isolation_scores,
        isolation_val_scores,
        window_timesteps,
        window_values,
        window_labels,
    )


def calculate_metrics(y_true, predictions, scores):
    return {
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "detected": int(predictions.sum()),
    }


try:
    (
        raw_values,
        timesteps,
        true_anomalies,
        lstm_errors,
        lstm_val_errors,
        isolation_scores,
        isolation_val_scores,
        window_timesteps,
        window_values,
        y_true,
    ) = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# Header
st.title("🚀 NASA Spacecraft Anomaly Detection")
st.markdown("### LSTM Autoencoder vs Isolation Forest — SMAP P-1")

st.caption(
    "Historical NASA spacecraft telemetry anomaly detection"
)

# Sidebar
st.sidebar.header("Detection Settings")

lstm_percentile = st.sidebar.slider(
    "LSTM Low-Error Percentile",
    min_value=1,
    max_value=30,
    value=5,
    step=1,
)

isolation_percentile = st.sidebar.slider(
    "Isolation Forest Reversed-Score Percentile",
    min_value=70,
    max_value=99,
    value=95,
    step=1,
)

show_lstm = st.sidebar.checkbox(
    "Show LSTM detections", value=True
)

show_isolation = st.sidebar.checkbox(
    "Show Isolation Forest detections", value=True
)


# Thresholds calibrated using validation scores only
lstm_threshold = np.percentile(
    lstm_val_errors, lstm_percentile
)

lstm_predictions = (
    lstm_errors < lstm_threshold
).astype(int)

# Reverse Isolation Forest score direction.
# Higher reversed score is treated as more anomalous.
isolation_reversed_scores = -isolation_scores
isolation_val_reversed_scores = -isolation_val_scores

isolation_threshold = np.percentile(
    isolation_val_reversed_scores,
    isolation_percentile,
)

isolation_predictions = (
    isolation_reversed_scores >= isolation_threshold
).astype(int)


# Metrics
lstm_metrics = calculate_metrics(
    y_true,
    lstm_predictions,
    -lstm_errors,
)

isolation_metrics = calculate_metrics(
    y_true,
    isolation_predictions,
    isolation_reversed_scores,
)


# Dataset overview
st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Telemetry Points", f"{len(raw_values):,}")
c2.metric("Anomaly Windows", f"{int(y_true.sum()):,}")
c3.metric("Normal Windows", f"{int((y_true == 0).sum()):,}")
c4.metric("Window Size", f"{WINDOW_SIZE} timesteps")

st.divider()


# Main telemetry graph
st.subheader("Telemetry & Anomaly Detection")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=timesteps,
        y=raw_values,
        mode="lines",
        name="Telemetry",
        line=dict(color="#3B82F6", width=1),
    )
)

# Actual anomaly intervals
first_anomaly = True

for start, end in true_anomalies:
    fig.add_vrect(
        x0=start,
        x1=end,
        fillcolor="red",
        opacity=0.20,
        line_width=0,
        annotation_text="Actual Anomaly" if first_anomaly else "",
        annotation_position="top left",
    )
    first_anomaly = False


# LSTM detections
if show_lstm:
    idx = np.where(lstm_predictions == 1)[0]

    fig.add_trace(
        go.Scatter(
            x=window_timesteps[idx],
            y=window_values[idx],
            mode="markers",
            name="LSTM Detected",
            marker=dict(
                color="#22C55E",
                size=7,
                symbol="x",
            ),
        )
    )


# Isolation Forest detections
if show_isolation:
    idx = np.where(isolation_predictions == 1)[0]

    fig.add_trace(
        go.Scatter(
            x=window_timesteps[idx],
            y=window_values[idx],
            mode="markers",
            name="Isolation Forest Detected",
            marker=dict(
                color="#F59E0B",
                size=7,
                symbol="diamond",
            ),
        )
    )


fig.update_layout(
    title="SMAP P-1 Telemetry Anomaly Detection",
    xaxis_title="Timestep",
    yaxis_title="Telemetry Value",
    height=600,
    hovermode="x unified",
    template="plotly_dark",
    legend=dict(orientation="h", y=1.08),
)

st.plotly_chart(fig, width="stretch")


# Model performance
st.subheader("Model Performance Comparison")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### LSTM Autoencoder")
    st.metric("F1-Score", f"{lstm_metrics['f1']:.4f}")
    st.metric("Precision", f"{lstm_metrics['precision']:.4f}")
    st.metric("Recall", f"{lstm_metrics['recall']:.4f}")
    st.metric("ROC-AUC", f"{lstm_metrics['roc_auc']:.4f}")
    st.metric("PR-AUC", f"{lstm_metrics['pr_auc']:.4f}")

    st.write(f"Detected anomalies: {lstm_metrics['detected']:,}")
    st.write(f"Validation threshold: {lstm_threshold:.6f}")
    st.write(f"Validation percentile: {lstm_percentile}th")


with col2:
    st.markdown("### Isolation Forest")
    st.metric("F1-Score", f"{isolation_metrics['f1']:.4f}")
    st.metric("Precision", f"{isolation_metrics['precision']:.4f}")
    st.metric("Recall", f"{isolation_metrics['recall']:.4f}")
    st.metric("ROC-AUC", f"{isolation_metrics['roc_auc']:.4f}")
    st.metric("PR-AUC", f"{isolation_metrics['pr_auc']:.4f}")

    st.write(
        f"Detected anomalies: {isolation_metrics['detected']:,}"
    )
    st.write(f"Validation threshold: {isolation_threshold:.6f}")
    st.write(f"Validation percentile: {isolation_percentile}th")


# Comparison table
comparison = pd.DataFrame(
    {
        "Metric": [
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "PR-AUC",
            "Detected Anomalies",
        ],
        "LSTM Autoencoder": [
            lstm_metrics["precision"],
            lstm_metrics["recall"],
            lstm_metrics["f1"],
            lstm_metrics["roc_auc"],
            lstm_metrics["pr_auc"],
            lstm_metrics["detected"],
        ],
        "Isolation Forest (Reversed)": [
            isolation_metrics["precision"],
            isolation_metrics["recall"],
            isolation_metrics["f1"],
            isolation_metrics["roc_auc"],
            isolation_metrics["pr_auc"],
            isolation_metrics["detected"],
        ],
    }
)

st.subheader("Detailed Comparison")
st.dataframe(comparison, hide_index=True, width="stretch")


# Research note
st.info(
    "**Evaluation methodology:** Detection thresholds are calibrated "
    "using validation scores only. Test labels are used only for "
    "final evaluation. The low-error LSTM and reversed Isolation "
    "Forest score directions are empirical hypotheses, not "
    "independently established anomaly rules."
)

st.caption(
    "Dataset: NASA SMAP P-1 | "
    "LSTM window size: 50 | "
    "Prediction alignment: final timestep of each window"
)
