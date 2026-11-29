
import os
import ast
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from huggingface_hub import hf_hub_download


def load_ground_truth(test_timesteps):

    csv_path = hf_hub_download(
        repo_id="appleparan/telemanom",
        filename="labeled_anomalies.csv",
        repo_type="dataset"
    )

    df = pd.read_csv(csv_path)
    row = df[df["chan_id"] == "P-1"]

    if row.empty:
        raise ValueError("Channel P-1 not found!")

    ranges = ast.literal_eval(
        row.iloc[0]["anomaly_sequences"]
    )

    labels = np.zeros(len(test_timesteps), dtype=int)

    for start, end in ranges:
        labels[
            (test_timesteps >= start) &
            (test_timesteps <= end)
        ] = 1

    return labels


def evaluate_model(name, scores, labels, threshold):

    # Higher score always means more anomalous.
    predictions = (scores > threshold).astype(int)

    return {
        "Model": name,
        "Threshold": threshold,
        "Detected": int(predictions.sum()),
        "Precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "Recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            labels, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(labels, scores),
        "PR-AUC": average_precision_score(labels, scores)
    }


def main():

    print("=" * 70)
    print(" NASA SPACECRAFT ANOMALY DETECTION - MODEL COMPARISON")
    print("=" * 70)

    # Load validation and test scores
    lstm_val_errors = np.load(
        "outputs/results/validation_reconstruction_errors.npy"
    )

    lstm_test_errors = np.load(
        "outputs/results/lstm_reconstruction_errors.npy"
    )

    isolation_val_scores = np.load(
        "outputs/results/isolation_forest_validation_scores.npy"
    )

    isolation_test_scores = np.load(
        "outputs/results/isolation_forest_scores.npy"
    )

    test_timesteps = np.load(
        "data/processed/test_timesteps.npy"
    )

    labels = load_ground_truth(test_timesteps)[49:]

    arrays = [
        lstm_test_errors,
        isolation_test_scores,
        labels
    ]

    if not all(len(array) == len(labels) for array in arrays):
        raise ValueError("Model scores and labels do not match!")

    if len(np.unique(labels)) < 2:
        raise ValueError("Test labels must contain both classes.")

    # --------------------------------------------------
    # LSTM: LOW reconstruction error = anomaly hypothesis
    # --------------------------------------------------

    lstm_scores = -lstm_test_errors
    lstm_val_scores = -lstm_val_errors

    lstm_threshold = np.percentile(
        lstm_val_scores, 95
    )

    # --------------------------------------------------
    # Isolation Forest: ORIGINAL score direction
    # --------------------------------------------------

    isolation_threshold = np.percentile(
        isolation_val_scores, 95
    )

    # --------------------------------------------------
    # Isolation Forest: REVERSED score direction
    # --------------------------------------------------

    isolation_reversed_scores = -isolation_test_scores
    isolation_reversed_val_scores = -isolation_val_scores

    isolation_reversed_threshold = np.percentile(
        isolation_reversed_val_scores, 95
    )

    # --------------------------------------------------
    # Evaluate all three approaches
    # --------------------------------------------------

    results = [

        evaluate_model(
            "LSTM - Low Error",
            lstm_scores,
            labels,
            lstm_threshold
        ),

        evaluate_model(
            "Isolation Forest - Original",
            isolation_test_scores,
            labels,
            isolation_threshold
        ),

        evaluate_model(
            "Isolation Forest - Reversed",
            isolation_reversed_scores,
            labels,
            isolation_reversed_threshold
        )
    ]

    comparison = pd.DataFrame(results)

    print("\nThresholds calibrated using validation data only.")
    print("Test labels used only for final evaluation.")

    print("\n========== MODEL PERFORMANCE ==========")

    print(
        comparison.to_string(
            index=False,
            float_format="%.4f"
        )
    )

    os.makedirs("outputs/results", exist_ok=True)

    comparison.to_csv(
        "outputs/results/model_performance_comparison.csv",
        index=False
    )

    print(
        "\nSaved: outputs/results/model_performance_comparison.csv"
    )


if __name__ == "__main__":
    main()
