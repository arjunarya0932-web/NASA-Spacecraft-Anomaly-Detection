from datasets import load_dataset
import pandas as pd

print("Loading NASA SMAP P-1 Dataset...")

dataset = load_dataset(
    "appleparan/telemanom",
    name="P-1"
)

# Convert training data into Pandas DataFrame
train_df = dataset["train"].to_pandas()

print("\n========== DATASET INFORMATION ==========")

print("\nTraining Shape:", train_df.shape)

print("\nFirst 5 Records:")
print(train_df.head())

print("\n========== TELEMETRY STATISTICS ==========")

print(train_df["value"].describe())

print("\n========== MISSING VALUES ==========")

print(train_df.isnull().sum().sum())

print("\nData exploration completed successfully!")