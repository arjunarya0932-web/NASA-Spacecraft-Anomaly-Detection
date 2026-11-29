
import ast
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

errors = np.load(
    "outputs/results/lstm_reconstruction_errors.npy"
)

timesteps = np.load(
    "data/processed/test_timesteps.npy"
)

# Load ground-truth anomaly ranges
csv_path = hf_hub_download(
    repo_id="appleparan/telemanom",
    filename="labeled_anomalies.csv",
    repo_type="dataset"
)

df = pd.read_csv(csv_path)
row = df[df["chan_id"] == "P-1"].iloc[0]

ranges = ast.literal_eval(row["anomaly_sequences"])

# Align labels with the last timestep of each window
window_timesteps = timesteps[49:]
labels = np.zeros(len(window_timesteps), dtype=int)

for start, end in ranges:
    labels[
        (window_timesteps >= start) &
        (window_timesteps <= end)
    ] = 1

anomaly_errors = errors[labels == 1]
normal_errors = errors[labels == 0]

print("\n========== ERROR COMPARISON ==========")

print("\nAnomaly windows:", len(anomaly_errors))
print("Normal windows:", len(normal_errors))

print("\nAnomaly error:")
print("Mean:", anomaly_errors.mean())
print("Median:", np.median(anomaly_errors))
print("Maximum:", anomaly_errors.max())

print("\nNormal error:")
print("Mean:", normal_errors.mean())
print("Median:", np.median(normal_errors))
print("Maximum:", normal_errors.max())

print("\n========== THRESHOLD OVERLAP ==========")

for percentile in [95, 97, 99]:
    threshold = np.percentile(errors, percentile)
    predictions = errors > threshold

    true_positives = np.sum(
        predictions & (labels == 1)
    )

    false_positives = np.sum(
        predictions & (labels == 0)
    )

    print(f"\n{percentile}th percentile threshold: {threshold:.6f}")
    print("True positives:", true_positives)
    print("False positives:", false_positives)
