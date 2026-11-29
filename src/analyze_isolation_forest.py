
import ast
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from huggingface_hub import hf_hub_download


def load_ground_truth(test_timesteps):
    csv_path = hf_hub_download(
        repo_id="appleparan/telemanom",
        filename="labeled_anomalies.csv",
        repo_type="dataset"
    )

    df = pd.read_csv(csv_path)
    row = df[df["chan_id"] == "P-1"].iloc[0]

    ranges = ast.literal_eval(row["anomaly_sequences"])

    labels = np.zeros(len(test_timesteps), dtype=int)

    for start, end in ranges:
        labels[
            (test_timesteps >= start) &
            (test_timesteps <= end)
        ] = 1

    return labels


def analyze():
    scores = np.load(
        "outputs/results/isolation_forest_scores.npy"
    )

    test_timesteps = np.load(
        "data/processed/test_timesteps.npy"
    )

    labels = load_ground_truth(test_timesteps)
    window_labels = labels[49:]

    if len(scores) != len(window_labels):
        raise ValueError("Score and label lengths do not match!")

    normal_scores = scores[window_labels == 0]
    anomaly_scores = scores[window_labels == 1]

    print("\nISOLATION FOREST SCORE ANALYSIS")
    print("=" * 45)

    print("\nNormal score mean:", normal_scores.mean())
    print("Anomaly score mean:", anomaly_scores.mean())

    print("\nNormal score median:", np.median(normal_scores))
    print("Anomaly score median:", np.median(anomaly_scores))

    print("\nScore percentiles:")
    for p in [50, 75, 90, 95, 99]:
        print(f"{p}th percentile:", np.percentile(scores, p))

    print("\nROC-AUC:", roc_auc_score(window_labels, scores))
    print("Inverse ROC-AUC:", roc_auc_score(window_labels, -scores))


if __name__ == "__main__":
    analyze()
