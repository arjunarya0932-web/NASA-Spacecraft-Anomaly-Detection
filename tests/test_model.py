import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.lstm_autoencoder import LSTMAutoencoder


def test_model_forward_pass():
    """Test 1: Model ka forward pass kaam kare aur output shape input ke barabar ho."""
    model = LSTMAutoencoder(input_size=1, hidden_size=32, seq_length=50, num_layers=1)
    model.eval()
    
    batch_size = 4
    seq_length = 50
    input_size = 1
    
    x = torch.randn(batch_size, seq_length, input_size)
    
    with torch.no_grad():
        output = model(x)
    
    assert output.shape == (batch_size, seq_length, input_size), \
        f"Expected shape {(batch_size, seq_length, input_size)}, got {output.shape}"
    print("✅ Model forward pass test passed")


def test_model_parameter_count():
    """Test 2: Model ke parameters count karein (sanity check)."""
    model = LSTMAutoencoder(input_size=1, hidden_size=32, seq_length=50, num_layers=1)
    
    total_params = sum(p.numel() for p in model.parameters())
    
    # Yeh number exact hona chahiye, lekin agar aap model architecture change karein toh update karna hoga
    assert total_params > 0, "Model has no parameters!"
    assert total_params < 100000, f"Model has too many parameters: {total_params}"
    print(f"✅ Model parameter test passed (Total: {total_params} params)")


def test_model_encoder_decoder_shapes():
    """Test 3: Encoder aur Decoder ka intermediate output check karein."""
    from src.lstm_autoencoder import LSTMEncoder, LSTMDecoder
    
    encoder = LSTMEncoder(input_size=1, hidden_size=32, num_layers=1)
    decoder = LSTMDecoder(hidden_size=32, output_size=1, seq_length=50, num_layers=1)
    
    x = torch.randn(2, 50, 1)
    
    with torch.no_grad():
        latent = encoder(x)
        assert latent.shape == (1, 2, 32), f"Encoder output shape wrong: {latent.shape}"
        
        reconstruction = decoder(latent)
        assert reconstruction.shape == (2, 50, 1), f"Decoder output shape wrong: {reconstruction.shape}"
    
    print("✅ Encoder/Decoder shape test passed")


if __name__ == "__main__":
    test_model_forward_pass()
    test_model_parameter_count()
    test_model_encoder_decoder_shapes()
    print("\n🎉 All model tests passed!")