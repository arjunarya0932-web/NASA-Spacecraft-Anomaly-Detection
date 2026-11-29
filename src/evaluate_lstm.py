
import os
import ast
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from huggingface_hub import hf_hub_download

from lstm_autoencoder import LSTMAutoencoder


def calculate_reconstruction_errors(X, model, device):
    tensor = torch.tensor(X, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=64,
        shuffle=False
    )

    errors = []

    model.eval()

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            reconstructed = model(batch)

            batch_errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=(1, 2)
            )

            errors.extend(batch_errors.cpu().numpy())

    return np.asarray(errors)


def get_ground_truth_labels(test_timesteps, channel_name="P-1"):
    print("\nLoading ground-truth labels...")

    csv_path = hf_hub_download(
        repo_id="appleparan/telemanom",
        filename="labeled_anomalies.csv",
        repo_type="dataset"
    )

    df = pd.read_csv(csv_path)
    channel_row = df[df["chan_id"] == channel_name]

    if channel_row.empty:
        raise ValueError(f"Channel {channel_name} not found!")

    anomaly_ranges = ast.literal_eval(
        channel_row.iloc[0]["anomaly_sequences"]
    )

    labels = np.zeros(len(test_timesteps), dtype=int)

    for start, end in anomaly_ranges:
        mask = (
            (test_timesteps >= start) &
            (test_timesteps <= end)
        )
        labels[mask] = 1

    print("Ground-truth anomalies:", labels.sum())

    return labels


def print_metrics(name, labels, predictions, scores):
    precision = precision_score(
        labels, predictions, zero_division=0
    )

    recall = recall_score(
        labels, predictions, zero_division=0
    )

    f1 = f1_score(
        labels, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

    print(f"\n{name}")
    print("-" * 45)
    print(f"Detected anomalies: {predictions.sum()}")
    print(f"Precision:          {precision:.4f}")
    print(f"Recall:             {recall:.4f}")
    print(f"F1-Score:           {f1:.4f}")
    print(f"ROC-AUC:            {roc_auc:.4f}")
    print(f"PR-AUC:             {pr_auc:.4f}")

    return {
        "approach": name,
        "detected": int(predictions.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


def evaluate_lstm():
    print("=" * 60)
    print(" LSTM AUTOENCODER - VALIDATION-BASED EVALUATION")
    print("=" * 60)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("\nUsing device:", device)

    X_val = np.load(
        "data/processed/X_val.npy"
    ).astype(np.float32)

    X_test = np.load(
        "data/processed/X_test.npy"
    ).astype(np.float32)

    test_timesteps = np.load(
        "data/processed/test_timesteps.npy"
    )

    model = LSTMAutoencoder(
        input_size=1,
        hidden_size=32,
        seq_length=50,
        num_layers=1
    ).to(device)

    model.load_state_dict(
        torch.load(
            "models/lstm_autoencoder.pth",
            map_location=device,
            weights_only=True
        )
    )

    print("\nCalculating validation reconstruction errors...")
    val_errors = calculate_reconstruction_errors(
        X_val, model, device
    )

    print("Calculating test reconstruction errors...")
    test_errors = calculate_reconstruction_errors(
        X_test, model, device
    )

    os.makedirs("outputs/results", exist_ok=True)

    np.save(
        "outputs/results/validation_reconstruction_errors.npy",
        val_errors
    )

    np.save(
        "outputs/results/lstm_reconstruction_errors.npy",
        test_errors
    )

    # Thresholds are calibrated ONLY from validation errors.
    low_threshold = np.percentile(val_errors, 5)
    high_threshold = np.percentile(val_errors, 95)

    print("\nValidation calibration")
    print("-" * 45)
    print(f"Validation samples:       {len(val_errors)}")
    print(f"Validation mean error:    {val_errors.mean():.6f}")
    print(f"Validation median error:  {np.median(val_errors):.6f}")
    print(f"Low-tail threshold (5%):  {low_threshold:.6f}")
    print(f"High-tail threshold (95%): {high_threshold:.6f}")

    # Align each test window with its final timestep.
    seq_length = X_test.shape[1]
    window_timesteps = test_timesteps[seq_length - 1:]

    if len(test_errors) != len(window_timesteps):
        raise ValueError("Prediction and timestep lengths do not match!")

    labels = get_ground_truth_labels(
        test_timesteps,
        channel_name="P-1"
    )

    window_labels = labels[seq_length - 1:]

    if len(test_errors) != len(window_labels):
        raise ValueError("Prediction and label lengths do not match!")

    if len(np.unique(window_labels)) < 2:
        raise ValueError("Test labels must contain both classes.")

    print("\nTest samples:", len(test_errors))
    print("Ground-truth anomaly windows:", window_labels.sum())

    # High reconstruction error hypothesis.
    high_predictions = (
        test_errors > high_threshold
    ).astype(int)

    # Low reconstruction error hypothesis.
    low_predictions = (
        test_errors < low_threshold
    ).astype(int)

    results = []

    # Higher error = more anomalous.
    results.append(
        print_metrics(
            "HIGH-ERROR ANOMALY HYPOTHESIS",
            window_labels,
            high_predictions,
            test_errors
        )
    )

    # Lower error = more anomalous.
    results.append(
        print_metrics(
            "LOW-ERROR ANOMALY HYPOTHESIS",
            window_labels,
            low_predictions,
            -test_errors
        )
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/results/lstm_evaluation_comparison.csv",
        index=False
    )

    with open(
        "outputs/results/lstm_evaluation.txt", "w"
    ) as file:
        file.write("LSTM Autoencoder - SMAP P-1\n")
        file.write("Thresholds calibrated using validation data only.\n")
        file.write("Test labels used only for final evaluation.\n\n")
        file.write(f"Validation samples: {len(val_errors)}\n")
        file.write(f"Test samples: {len(test_errors)}\n")
        file.write(f"Low threshold: {low_threshold:.6f}\n")
        file.write(f"High threshold: {high_threshold:.6f}\n\n")
        file.write(results_df.to_string(index=False))
        file.write("\n")

    print("\nEvaluation files saved successfully.")
    print("outputs/results/lstm_evaluation.txt")
    print("outputs/results/lstm_evaluation_comparison.csv")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_lstm()
