
import os
import ast
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from huggingface_hub import hf_hub_download


def load_ground_truth(test_timesteps):
    print("\nLoading ground-truth labels...")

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


def run_isolation_forest():

    print("=" * 60)
    print(" ISOLATION FOREST - VALIDATION-BASED EVALUATION")
    print("=" * 60)

    # Load processed datasets
    X_train = np.load(
        "data/processed/X_train.npy"
    ).astype(np.float32)

    X_val = np.load(
        "data/processed/X_val.npy"
    ).astype(np.float32)

    X_test = np.load(
        "data/processed/X_test.npy"
    ).astype(np.float32)

    test_timesteps = np.load(
        "data/processed/test_timesteps.npy"
    )

    # Flatten each window into 50 features
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_val_flat = X_val.reshape(len(X_val), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    print("\nTraining shape:", X_train_flat.shape)
    print("Validation shape:", X_val_flat.shape)
    print("Testing shape:", X_test_flat.shape)

    # Train using training data only
    model = IsolationForest(
        n_estimators=200,
        contamination=0.1,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Isolation Forest...")
    model.fit(X_train_flat)

    # Higher score = more anomalous
    val_scores = -model.decision_function(X_val_flat)
    test_scores = -model.decision_function(X_test_flat)

    # Calibrate threshold using validation data only
    threshold = np.percentile(val_scores, 95)

    print("\nValidation calibration")
    print("-" * 45)
    print("Validation samples:", len(val_scores))
    print("Validation mean score:", round(val_scores.mean(), 6))
    print("Validation 95th percentile:", round(threshold, 6))

    # Generate test predictions using frozen threshold
    predictions = (test_scores > threshold).astype(int)

    # Align labels with final timestep of each window
    seq_length = X_test.shape[1]

    labels = load_ground_truth(test_timesteps)
    window_labels = labels[seq_length - 1:]

    if len(test_scores) != len(window_labels):
        raise ValueError("Score and label lengths do not match!")

    if len(np.unique(window_labels)) < 2:
        raise ValueError("Test labels must contain both classes.")

    # Final evaluation
    precision = precision_score(
        window_labels, predictions, zero_division=0
    )

    recall = recall_score(
        window_labels, predictions, zero_division=0
    )

    f1 = f1_score(
        window_labels, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(
        window_labels, test_scores
    )

    pr_auc = average_precision_score(
        window_labels, test_scores
    )

    print("\n========== ISOLATION FOREST RESULTS ==========")
    print("Threshold (validation 95th percentile):", round(threshold, 6))
    print("Detected anomalies:", predictions.sum())
    print("Actual anomaly windows:", window_labels.sum())

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    # Save results
    os.makedirs("outputs/results", exist_ok=True)

    np.save(
        "outputs/results/isolation_forest_scores.npy",
        test_scores
    )

    np.save(
        "outputs/results/isolation_forest_validation_scores.npy",
        val_scores
    )

    with open(
        "outputs/results/isolation_forest_evaluation.txt",
        "w"
    ) as f:
        f.write("Isolation Forest - SMAP P-1\n")
        f.write("Threshold method: Validation 95th percentile\n")
        f.write("Test labels used only for final evaluation.\n\n")
        f.write(f"Threshold: {threshold:.6f}\n")
        f.write(f"Detected anomalies: {predictions.sum()}\n")
        f.write(f"Actual anomaly windows: {window_labels.sum()}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"PR-AUC: {pr_auc:.4f}\n")

    print("\nResults saved successfully!")
    print("outputs/results/isolation_forest_evaluation.txt")
    print("=" * 60)


if __name__ == "__main__":
    run_isolation_forest()
