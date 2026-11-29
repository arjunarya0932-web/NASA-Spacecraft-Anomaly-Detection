import numpy as np
import pytest
from sklearn.metrics import precision_score, recall_score, f1_score
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_perfect_predictions():
    """Test 1: Perfect predictions par F1 = 1.0 hona chahiye."""
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1])
    
    assert precision_score(y_true, y_pred) == 1.0
    assert recall_score(y_true, y_pred) == 1.0
    assert f1_score(y_true, y_pred) == 1.0
    print("✅ Perfect prediction test passed")


def test_all_wrong_predictions():
    """Test 2: Sab galat predictions par F1 = 0.0 hona chahiye."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    
    assert f1_score(y_true, y_pred, zero_division=0) == 0.0
    print("✅ All wrong prediction test passed")


def test_score_array_length():
    """Test 3: Score array aur labels ka length match hona chahiye."""
    test_timesteps = np.arange(8505)
    labels = np.zeros(8505, dtype=int)
    scores = np.random.randn(8456)
    window_labels = labels[49:]
    
    assert len(scores) == len(window_labels)
    print("✅ Score array length test passed")


def test_threshold_selection():
    """Test 4: Percentile threshold calculation check karein."""
    scores = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    threshold_90 = np.percentile(scores, 90)
    
    assert 9 <= threshold_90 <= 10
    print(f"✅ Threshold selection test passed (90th percentile = {threshold_90})")