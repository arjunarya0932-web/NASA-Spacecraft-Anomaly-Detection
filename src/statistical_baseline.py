import numpy as np
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
import pandas as pd
import os
from huggingface_hub import hf_hub_download


def load_processed_data():
    X_train = np.load("data/processed/X_train.npy")
    X_test = np.load("data/processed/X_test.npy")
    test_raw = np.load("data/processed/test_raw_values.npy")
    test_timesteps = np.load("data/processed/test_timesteps.npy")
    scaler = joblib.load("data/processed/scaler.pkl")
    return X_train, X_test, test_raw, test_timesteps, scaler


def get_ground_truth_labels(test_timesteps, channel_name="P-1"):
    """
    labeled_anomalies.csv se SMAP P-1 ke anomalies ke ranges load karein
    aur timesteps ke against binary labels banayein.
    """
    print("\nLoading labeled_anomalies.csv from Hugging Face...")
    
    try:
        csv_path = hf_hub_download(
            repo_id="appleparan/telemanom",
            filename="labeled_anomalies.csv",
            repo_type="dataset"
        )
        df = pd.read_csv(csv_path)
        print(f"CSV loaded. Columns: {df.columns.tolist()}")
        print(f"Total labeled channels: {len(df)}")
        
        # SMAP P-1 row filter karein
        channel_row = df[df['chan_id'] == channel_name]
        
        if channel_row.empty:
            print(f"Channel {channel_name} not found in CSV.")
            return None
        
        row = channel_row.iloc[0]
        print(f"\nChannel: {row['chan_id']}")
        print(f"Spacecraft: {row['spacecraft']}")
        print(f"Anomaly sequences: {row['anomaly_sequences']}")
        
        # anomaly_sequences string ko parse karein
        import ast
        anomaly_ranges = ast.literal_eval(row['anomaly_sequences'])
        print(f"Parsed anomaly ranges: {anomaly_ranges}")
        
        # Test timesteps ke against binary labels banayein
        labels = np.zeros(len(test_timesteps), dtype=int)
        
        for start, end in anomaly_ranges:
            # Find indices in test_timesteps that fall in this range
            mask = (test_timesteps >= start) & (test_timesteps <= end)
            labels[mask] = 1
        
        anomaly_count = labels.sum()
        print(f"\nGround truth: {anomaly_count} / {len(labels)} timesteps are anomalies")
        print(f"Anomaly percentage: {anomaly_count / len(labels) * 100:.2f}%")
        
        return labels
        
    except Exception as e:
        print(f"Error loading labels: {e}")
        return None


def statistical_baseline():
    print("=" * 60)
    print(" STATISTICAL BASELINE - Z-SCORE METHOD")
    print("=" * 60)
    
    X_train, X_test, test_raw, test_timesteps, scaler = load_processed_data()
    print(f"\nTraining sequences: {X_train.shape}")
    print(f"Testing sequences: {X_test.shape}")
    
    train_mean = np.mean(X_train)
    train_std = np.std(X_train)
    print(f"\nTraining mean: {train_mean:.4f}")
    print(f"Training std: {train_std:.4f}")
    
    test_values_scaled = X_test[:, -1, 0]
    z_scores = np.abs((test_values_scaled - train_mean) / train_std)
    
    print(f"\nZ-score statistics:")
    print(f"  Min: {z_scores.min():.4f}")
    print(f"  Max: {z_scores.max():.4f}")
    print(f"  Mean: {z_scores.mean():.4f}")
    print(f"  95th percentile: {np.percentile(z_scores, 95):.4f}")
    print(f"  99th percentile: {np.percentile(z_scores, 99):.4f}")
    
    thresholds = [2.0, 2.5, 3.0, 3.5, 4.0]
    
    print("\n" + "=" * 60)
    print(" THRESHOLD ANALYSIS")
    print("=" * 60)
    
    for thresh in thresholds:
        predictions = (z_scores > thresh).astype(int)
        anomaly_count = predictions.sum()
        anomaly_pct = (anomaly_count / len(predictions)) * 100
        print(f"\nThreshold {thresh}:")
        print(f"  Detected anomalies: {anomaly_count} / {len(predictions)} ({anomaly_pct:.2f}%)")
    
    # Ground truth comparison
    print("\n" + "=" * 60)
    print(" GROUND TRUTH COMPARISON")
    print("=" * 60)
    
    labels = get_ground_truth_labels(test_timesteps, channel_name="P-1")
    
    if labels is not None:
        # Har window ka label = window ke last timestep ka label
        # Sliding window (50) ki wajah se alignment karein
        SEQ_LENGTH = 50
        # X_test[i] = test_timesteps[i] se test_timesteps[i+49] tak
        # Toh window i ka "current" timestep = test_timesteps[i+49]
        window_labels = labels[SEQ_LENGTH - 1:]
        
        best_f1 = 0
        best_thresh = 0
        best_metrics = None
        
        for thresh in thresholds:
            predictions = (z_scores > thresh).astype(int)
            
            # Length match karein
            min_len = min(len(predictions), len(window_labels))
            pred = predictions[:min_len]
            true = window_labels[:min_len]
            
            if true.sum() > 0:
                precision = precision_score(true, pred, zero_division=0)
                recall = recall_score(true, pred, zero_division=0)
                f1 = f1_score(true, pred, zero_division=0)
                
                print(f"\nThreshold {thresh}:")
                print(f"  Precision: {precision:.4f}")
                print(f"  Recall: {recall:.4f}")
                print(f"  F1-Score: {f1:.4f}")
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
                    best_metrics = (precision, recall, f1)
        
        print("\n" + "=" * 60)
        if best_metrics:
            print(f" BEST RESULT: Threshold={best_thresh}")
            print(f"  Precision: {best_metrics[0]:.4f}")
            print(f"  Recall: {best_metrics[1]:.4f}")
            print(f"  F1-Score: {best_metrics[2]:.4f}")
        print("=" * 60)
        
        # Results save karein
        os.makedirs("outputs/results", exist_ok=True)
        with open("outputs/results/statistical_baseline.txt", "w") as f:
            f.write(f"Statistical Baseline Results (Z-Score)\n")
            f.write(f"Channel: SMAP P-1\n")
            f.write(f"Best Threshold: {best_thresh}\n")
            if best_metrics:
                f.write(f"Precision: {best_metrics[0]:.4f}\n")
                f.write(f"Recall: {best_metrics[1]:.4f}\n")
                f.write(f"F1-Score: {best_metrics[2]:.4f}\n")
        print("\nResults saved to outputs/results/statistical_baseline.txt")


if __name__ == "__main__":
    statistical_baseline()