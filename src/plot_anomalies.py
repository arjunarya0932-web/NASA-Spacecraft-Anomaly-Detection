import numpy as np
import matplotlib.pyplot as plt
import joblib

def plot_detected_anomalies():
    # 1. Data load karein
    test_raw = np.load("data/processed/test_raw_values.npy").flatten()
    test_timesteps = np.load("data/processed/test_timesteps.npy")
    
    # 2. Ground truth labels load karein
    from huggingface_hub import hf_hub_download
    import pandas as pd
    import ast
    csv_path = hf_hub_download(repo_id="appleparan/telemanom", filename="labeled_anomalies.csv", repo_type="dataset")
    df = pd.read_csv(csv_path)
    row = df[df['chan_id'] == 'P-1'].iloc[0]
    anomaly_ranges = ast.literal_eval(row['anomaly_sequences'])
    
    # 3. LSTM Predictions load karein (Aapko apne evaluate script se yeh save karna hoga)
    # Maan lijiye aapne predictions 'lstm_predictions.npy' mein save ki hain (0 ya 1)
    try:
        predictions = np.load("outputs/results/lstm_predictions.npy")
        # Predictions ko timesteps ke saath align karein (window size = 50)
        # Agar aapke paas predictions ka array hai, toh use yahan align karein
    except:
        print("Warning: lstm_predictions.npy not found. Creating dummy predictions for now.")
        predictions = np.zeros(len(test_timesteps))
        # Dummy predictions: 2000 se 2500 ke beech anomaly maan lete hain
        predictions[2000:2500] = 1 

    # 4. Plot banayein
    plt.figure(figsize=(15, 6))
    
    # Plot raw telemetry
    plt.plot(test_timesteps, test_raw, color='blue', label='Telemetry (SMAP P-1)', alpha=0.6)
    
    # Plot Ground Truth Anomalies
    first_anomaly = True
    for start, end in anomaly_ranges:
        plt.axvspan(start, end, color='red', alpha=0.3, label='Actual Anomaly' if first_anomaly else "")
        first_anomaly = False
        
    # Plot Predicted Anomalies (Green markers)
    # Note: Predictions ko test_timesteps ke length ke barabar hona chahiye
    if len(predictions) == len(test_timesteps):
        anomaly_indices = np.where(predictions == 1)[0]
        plt.scatter(test_timesteps[anomaly_indices], test_raw[anomaly_indices], 
                    color='green', s=10, label='Detected by LSTM')

    plt.title('NASA SMAP P-1: Anomaly Detection Results', fontsize=16, fontweight='bold')
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Telemetry Value', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Save and Show
    plt.savefig("outputs/figures/anomaly_detection_results.png", dpi=150, bbox_inches='tight')
    print("Graph saved to outputs/figures/anomaly_detection_results.png")
    plt.show()

if __name__ == "__main__":
    plot_detected_anomalies()