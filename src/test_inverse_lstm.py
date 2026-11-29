
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

errors = np.load(
    "outputs/results/lstm_reconstruction_errors.npy"
)

timesteps = np.load(
    "data/processed/test_timesteps.npy"
)

import pandas as pd
import ast
from huggingface_hub import hf_hub_download

csv_path = hf_hub_download(
    repo_id="appleparan/telemanom",
    filename="labeled_anomalies.csv",
    repo_type="dataset"
)

df = pd.read_csv(csv_path)
row = df[df["chan_id"] == "P-1"].iloc[0]

ranges = ast.literal_eval(row["anomaly_sequences"])

window_timesteps = timesteps[49:]
labels = np.zeros(len(window_timesteps), dtype=int)

for start, end in ranges:
    labels[
        (window_timesteps >= start) &
        (window_timesteps <= end)
    ] = 1

# Lower reconstruction error = higher anomaly score
anomaly_scores = -errors

print("\n========== INVERSE LSTM EVALUATION ==========")

auc = roc_auc_score(labels, anomaly_scores)
print(f"\nROC-AUC: {auc:.4f}")

for percentile in [5, 10, 15, 20]:
    threshold = np.percentile(errors, percentile)

    predictions = (errors < threshold).astype(int)

    precision = precision_score(
        labels, predictions, zero_division=0
    )
    recall = recall_score(
        labels, predictions, zero_division=0
    )
    f1 = f1_score(
        labels, predictions, zero_division=0
    )

    print(f"\nLow-error percentile: {percentile}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Detected anomalies: {predictions.sum()}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

