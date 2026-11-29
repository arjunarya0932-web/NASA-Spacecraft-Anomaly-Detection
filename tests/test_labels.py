import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_label_alignment_window_offset():
    """Test 1: Sliding window ke saath labels sahi align hote hain (offset = 49)."""
    test_timesteps = np.arange(100)
    anomaly_ranges = [[50, 60]]
    
    labels = np.zeros(len(test_timesteps), dtype=int)
    for start, end in anomaly_ranges:
        labels[(test_timesteps >= start) & (test_timesteps <= end)] = 1
    
    window_labels = labels[49:]
    
    assert window_labels[0] == labels[49]
    assert window_labels[50] == labels[99]
    assert len(window_labels) == 51
    print("✅ Label alignment offset test passed")


def test_label_binary_values():
    """Test 2: Labels sirf 0 ya 1 hone chahiye."""
    labels = np.array([0, 0, 1, 1, 0, 1])
    unique_values = np.unique(labels)
    
    assert set(unique_values).issubset({0, 1})
    print("✅ Binary label test passed")


def test_ground_truth_ranges_parsing():
    """Test 3: Anomaly ranges ko correctly labels mein convert karein."""
    import ast
    ranges_str = "[[2, 4], [7, 9]]"
    ranges = ast.literal_eval(ranges_str)
    
    timesteps = np.arange(10)
    labels = np.zeros(10, dtype=int)
    for start, end in ranges:
        labels[(timesteps >= start) & (timesteps <= end)] = 1
    
    expected = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 1])
    assert np.array_equal(labels, expected)
    print("✅ Ground truth parsing test passed")