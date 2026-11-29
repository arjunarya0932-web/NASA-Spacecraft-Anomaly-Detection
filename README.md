# NASA Spacecraft Anomaly Detection
## 🚀 Live Demo

Explore the deployed NASA Spacecraft Anomaly Detection Dashboard:

**[Open Live Dashboard](https://nasa-spacecraft-anomaly-detection-8ex5xuhfvgpueptwpjfkzj.streamlit.app/)**

A machine learning project that investigates anomaly detection in historical NASA spacecraft telemetry using deep learning and traditional machine learning techniques.

The project uses the NASA SMAP (Soil Moisture Active Passive) telemetry dataset and compares an LSTM Autoencoder with Isolation Forest. An interactive Streamlit dashboard visualizes telemetry, anomaly intervals, model detections, and evaluation metrics.

## Project Overview

Spacecraft generate continuous telemetry data that can contain unusual patterns. Detecting these patterns can help identify data segments that deserve further investigation.

This project explores three approaches:

- LSTM Autoencoder
- Isolation Forest
- Statistical Z-Score Baseline

The current model comparison focuses on the LSTM Autoencoder and Isolation Forest.

## Dataset

## Telemetry Visualization

![NASA SMAP P-1 Telemetry](docs/images/smap_p1_telemetry.png)

## LSTM Reconstruction Error Analysis

![LSTM Reconstruction Errors](docs/images/lstm_reconstruction_errors.png)

**Dataset:** [NASA SMAP/MSL Telemetry Anomaly Detection Benchmark](https://huggingface.co/datasets/appleparan/telemanom)

**Channel:** SMAP P-1

| Property | Value |
|---|---:|
| Original training samples | 2,872 |
| Original testing samples | 8,505 |
| Original features | 26 |
| Features currently used | 1 (`value`) |
| Sequence length | 50 |
| Training raw samples after split | 2,297 |
| Validation raw samples | 575 |
| Training windows | 2,248 |
| Validation windows | 526 |
| Testing windows | 8,456 |
| Ground-truth anomaly windows | 751 |

The current implementation uses only the univariate `value` telemetry feature. The 24 command features are excluded.

### Data Preprocessing

- The original training data is divided chronologically into 80% training and 20% validation portions.
- StandardScaler is fitted using training data only.
- The fitted scaler transforms validation and test data.
- Sliding windows of 50 consecutive timesteps are generated separately for training, validation, and testing.
- Each prediction is aligned with the final timestep of its corresponding window.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy and Pandas | Data processing |
| Scikit-learn | Scaling, Isolation Forest, evaluation |
| PyTorch | LSTM Autoencoder |
| Hugging Face Datasets | Dataset loading |
| Matplotlib | Data visualization |
| Plotly | Interactive charts |
| Streamlit | Dashboard |
| Pytest | Automated testing |

## Project Workflow

1. Dataset loading
2. Exploratory data analysis
3. Telemetry visualization
4. Chronological training and validation split
5. Data scaling and preprocessing
6. Sliding-window generation
7. Statistical baseline exploration
8. LSTM Autoencoder training
9. Reconstruction error analysis
10. Isolation Forest training
11. Validation-based threshold calibration
12. Model comparison
13. Interactive dashboard
14. Automated testing

## Models

### 1. LSTM Autoencoder

A sequence-based neural network trained to reconstruct telemetry windows.

**Configuration:**

- Input features: 1
- Hidden size: 32
- Sequence length: 50
- Number of LSTM layers: 1
- Batch size: 64
- Learning rate: 0.001
- Maximum epochs: 50
- Early stopping patience: 10
- Optimizer: Adam
- Loss function: Mean Squared Error

The model calculates reconstruction error across each complete 50-timestep window.

An experimental observation in this implementation is that lower reconstruction errors were more strongly associated with labeled anomaly windows than higher errors. Therefore, inverse reconstruction error is explored as an anomaly score.

This is an empirical observation for this dataset and model configuration, not a universal anomaly detection rule.

### 2. Isolation Forest

Isolation Forest is used as a traditional unsupervised anomaly detection approach.

Each 50-timestep window is flattened into a 50-dimensional feature vector.

**Configuration:**

- Number of estimators: 200
- Contamination: 0.1
- Random state: 42
- Training data: Training windows only

The original Isolation Forest score direction performed poorly in the current experiment. Reversing the score direction improved ranking performance, so both directions were investigated.

### 3. Statistical Z-Score Baseline

A statistical Z-Score baseline was implemented during the initial experiments to provide a simple reference approach.

Its earlier exploratory results are not included in the current final model comparison because the preprocessing and evaluation pipeline has since changed.

## Evaluation Methodology

To reduce test-set threshold leakage:

- Detection thresholds are calibrated using validation scores.
- Test labels are not used to select thresholds.
- Test labels are used only for final evaluation.
- Precision, Recall, F1-Score, ROC-AUC, and PR-AUC are calculated on the test set.

The current experiments use two empirical score-direction hypotheses:

- LSTM: Lower reconstruction error indicates a possible anomaly.
- Isolation Forest: Reversed anomaly scores are investigated, with higher reversed scores indicating possible anomalies.

These directions are experimental choices based on observed behavior. They are not independently established anomaly rules.

## Experimental Results

Current results from the validation-calibrated evaluation pipeline:

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| LSTM - Low Error | 0.2056 | 0.3595 | 0.2616 | 0.6863 | 0.2980 |
| Isolation Forest - Original | 0.0000 | 0.0000 | 0.0000 | 0.3870 | 0.0663 |
| Isolation Forest - Reversed | 0.1228 | 0.1518 | 0.1358 | 0.6130 | 0.1846 |

### Results Interpretation

- LSTM Autoencoder achieved the strongest performance among the evaluated configurations.
- Reversing the Isolation Forest score direction improved its ranking metrics.
- Isolation Forest still performed below the LSTM Autoencoder.
- The results indicate that further experimentation is needed to improve anomaly detection performance.

These results are specific to SMAP P-1, the selected univariate feature, window size, model configurations, and evaluation methodology. They should not be generalized to other spacecraft channels without further testing.

## Interactive Dashboard

The Streamlit dashboard provides:

- SMAP P-1 telemetry visualization
- Ground-truth anomaly intervals
- LSTM Autoencoder detections
- Isolation Forest detections
- Adjustable validation-percentile thresholds
- Model visibility controls
- Precision, Recall, F1-Score, ROC-AUC, and PR-AUC
- Detailed model comparison table

The dashboard uses validation-calibrated thresholds and evaluates predictions against the test labels.

## Installation

Clone the repository:

```bash
git clone [YOUR_GITHUB_REPOSITORY_URL](https://github.com/arjunarya0932-web/NASA-Spacecraft-Anomaly-Detection.git)
cd NASA-Spacecraft-Anomaly-Detection
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation may require platform-specific adjustments.

## Running the Project

Run preprocessing:

```bash
python src/preprocess_data.py
```

Train the LSTM Autoencoder:

```bash
python src/train_lstm.py
```

Evaluate the LSTM Autoencoder:

```bash
python src/evaluate_lstm.py
```

Run Isolation Forest:

```bash
python src/isolation_forest.py
```

Compare models:

```bash
python src/compare_models.py
```

Launch the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

## Automated Testing

The project currently includes 15 automated tests.

Run the tests:

```bash
python -m pytest -v
```

**Latest verified result: 15 passed in 2.94 seconds.**

Tests cover:

- Data preprocessing and sequence generation
- LSTM architecture and output shapes
- Anomaly label alignment
- Evaluation metrics and threshold behavior

## Project Structure

```text
```text
NASA-Spacecraft-Anomaly-Detection/
├── dashboard/
│   └── app.py
├── src/
│   ├── main.py
│   ├── explore_data.py
│   ├── visualize_data.py
│   ├── preprocess_data.py
│   ├── statistical_baseline.py
│   ├── lstm_autoencoder.py
│   ├── train_lstm.py
│   ├── evaluate_lstm.py
│   ├── isolation_forest.py
│   ├── compare_models.py
│   ├── analyze_isolation_forest.py
│   ├── analyze_lstm_error_overlap.py
│   ├── plot_anomalies.py
│   ├── plot_results.py
│   ├── test_inverse_lstm.py
│   └── visualize_lstm_errors.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   ├── test_labels.py
│   └── test_metrics.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Limitations

- Only one telemetry feature is currently used.
- The 24 command features are excluded.
- The score directions are empirical hypotheses.
- Isolation Forest performance is relatively weak in the current feature representation.
- Evaluation currently focuses on one SMAP channel.
- Results may vary across channels and model configurations.
- Additional validation and independent experiments are needed.

## Future Improvements

- Explore multivariate telemetry modelling.
- Investigate alternative anomaly scoring strategies.
- Experiment with different sequence models.
- Evaluate on additional SMAP and MSL channels.
- Improve anomaly detection precision and recall.
- Add more robust model validation.
- Expand automated testing.
- Improve dashboard visualization and analysis.

## Project Status

**Implemented:**

- Data loading and preprocessing
- LSTM Autoencoder training
- Isolation Forest experiments
- Model evaluation and comparison
- Validation-based threshold calibration
- Interactive Streamlit dashboard
- 15 passing automated tests

**In progress:**

- Final documentation review
- Additional model experiments
- GitHub portfolio preparation

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

The NASA SMAP/MSL dataset is provided separately and remains subject
to its original dataset license and terms.
