import numpy as np
import pytest
import sys
import os

# src folder ko path mein add karein taaki imports kaam karein
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocess_data import create_sequences


def test_output_shape():
    """Test 1: Output shape sahi honi chahiye."""
    data = np.arange(10).reshape(-1, 1)  # 10 samples
    seq_length = 3
    
    result = create_sequences(data, seq_length)
    
    # Expected windows: 10 - 3 + 1 = 8
    assert result.shape == (8, 3, 1), f"Expected (8, 3, 1), got {result.shape}"
    print("✅ Shape test passed")


def test_window_ordering():
    """Test 2: Windows ka order sahi hona chahiye (sliding)."""
    data = np.array([[1], [2], [3], [4], [5]])
    seq_length = 3
    
    result = create_sequences(data, seq_length)
    
    # Expected windows:
    # [1, 2, 3], [2, 3, 4], [3, 4, 5]
    expected = np.array([
        [[1], [2], [3]],
        [[2], [3], [4]],
        [[3], [4], [5]]
    ])
    
    assert np.array_equal(result, expected), f"Windows order galat hai. Got:\n{result}"
    print("✅ Window ordering test passed")


def test_sequence_length_larger_than_data():
    """Test 3: Agar seq_length data se bada ho, toh empty array return ho."""
    data = np.arange(5).reshape(-1, 1)  # 5 samples
    seq_length = 10  # 5 se bada
    
    result = create_sequences(data, seq_length)
    
    # Kyunki len(data) - seq_length + 1 = 5 - 10 + 1 = -4
    # range(-4) empty hota hai, toh result empty hona chahiye
    assert len(result) == 0, f"Expected empty array, got shape {result.shape}"
    print("✅ Large sequence length test passed")


def test_sequence_length_one():
    """Test 4: Agar seq_length = 1 ho, toh har point apna window ho."""
    data = np.array([[10], [20], [30]])
    seq_length = 1
    
    result = create_sequences(data, seq_length)
    
    # Har element apna window
    expected = np.array([
        [[10]],
        [[20]],
        [[30]]
    ])
    
    assert np.array_equal(result, expected), f"Seq length 1 test failed. Got:\n{result}"
    print("✅ Sequence length 1 test passed")


def test_scaled_data_shape():
    """Test 5: Scaled data (float) ke saath bhi kaam kare."""
    data = np.random.randn(20, 1).astype(np.float32)
    seq_length = 5
    
    result = create_sequences(data, seq_length)
    
    assert result.shape == (16, 5, 1)
    assert result.dtype == np.float32
    print("✅ Scaled data test passed")


if __name__ == "__main__":
    test_output_shape()
    test_window_ordering()
    test_sequence_length_larger_than_data()
    test_sequence_length_one()
    test_scaled_data_shape()
    print("\n🎉 All tests passed!")