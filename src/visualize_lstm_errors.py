
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

# Load reconstruction errors
errors = np.load(
    "outputs/results/lstm_reconstruction_errors.npy"
)

# Load test timesteps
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

import ast
anomaly_ranges = ast.literal_eval(row["anomaly_sequences"])

# Align errors with the last timestep of each window
window_timesteps = timesteps[49:]

plt.figure(figsize=(15, 6))

plt.plot(
    window_timesteps,
    errors,
    linewidth=0.8,
    label="LSTM Reconstruction Error"
)

# Mark actual anomaly intervals
for start, end in anomaly_ranges:
    plt.axvspan(
        start,
        end,
        alpha=0.2,
        color="red"
    )

plt.xlabel("Timestep")
plt.ylabel("Reconstruction Error")
plt.title("LSTM Reconstruction Errors - SMAP P-1")
plt.legend()
plt.grid(alpha=0.3)

os.makedirs("outputs/figures", exist_ok=True)

plt.savefig(
    "outputs/figures/lstm_reconstruction_errors.png",
    dpi=150,
    bbox_inches="tight"
)

print("Graph saved successfully!")
