
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
import joblib
import os


def create_sequences(data, seq_length):
    """Create sliding windows for time-series data."""
    xs = []

    for i in range(len(data) - seq_length + 1):
        xs.append(data[i:i + seq_length])

    return np.array(xs)


def preprocess_data():
    print("Loading SMAP P-1 dataset...")

    dataset = load_dataset(
        "appleparan/telemanom",
        name="P-1"
    )

    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    print("\nOriginal Training Shape:", train_df.shape)
    print("Original Testing Shape:", test_df.shape)

    train_values = train_df["value"].values.reshape(-1, 1)
    test_values = test_df["value"].values.reshape(-1, 1)

    # Chronological 80/20 split
    split_index = int(len(train_values) * 0.80)

    train_part = train_values[:split_index]
    val_part = train_values[split_index:]

    # Fit scaler ONLY on training portion
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_part)
    val_scaled = scaler.transform(val_part)
    test_scaled = scaler.transform(test_values)

    SEQ_LENGTH = 50

    print(f"\nCreating sequences of length {SEQ_LENGTH}...")

    # Create windows separately to prevent overlap
    X_train = create_sequences(train_scaled, SEQ_LENGTH)
    X_val = create_sequences(val_scaled, SEQ_LENGTH)
    X_test = create_sequences(test_scaled, SEQ_LENGTH)

    os.makedirs("data/processed", exist_ok=True)

    np.save("data/processed/X_train.npy", X_train)
    np.save("data/processed/X_val.npy", X_val)
    np.save("data/processed/X_test.npy", X_test)

    np.save(
        "data/processed/test_raw_values.npy",
        test_values
    )

    np.save(
        "data/processed/test_timesteps.npy",
        test_df["timestep"].values
    )

    joblib.dump(
        scaler,
        "data/processed/scaler.pkl"
    )

    print("\n========== PREPROCESSING RESULTS ==========")
    print("Training raw samples:", len(train_part))
    print("Validation raw samples:", len(val_part))
    print("Training sequences:", X_train.shape)
    print("Validation sequences:", X_val.shape)
    print("Testing sequences:", X_test.shape)

    print("\nAll files saved successfully!")
    print("Preprocessing completed!")


if __name__ == "__main__":
    preprocess_data()
