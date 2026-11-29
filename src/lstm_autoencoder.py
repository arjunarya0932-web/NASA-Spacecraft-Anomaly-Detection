import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """Encoder: Sequence ko compressed representation mein convert karta hai."""
    
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super(LSTMEncoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        # output shape: (batch, seq_len, hidden_size)
        # hidden shape: (num_layers, batch, hidden_size)
        output, (hidden, cell) = self.lstm(x)
        return hidden  # Last hidden state = compressed representation


class LSTMDecoder(nn.Module):
    """Decoder: Latent vector se original sequence reconstruct karta hai."""
    
    def __init__(self, hidden_size=32, output_size=1, seq_length=50, num_layers=1):
        super(LSTMDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.seq_length = seq_length
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
    
    def forward(self, latent):
        # latent shape: (num_layers, batch, hidden_size)
        # Repeat latent vector seq_length times as input
        batch_size = latent.shape[1]
        # Decoder input: repeated latent
        decoder_input = latent[-1].unsqueeze(1).repeat(1, self.seq_length, 1)
        # decoder_input shape: (batch, seq_length, hidden_size)
        
        output, _ = self.lstm(decoder_input, (latent, torch.zeros_like(latent)))
        # output shape: (batch, seq_length, hidden_size)
        
        reconstruction = self.output_layer(output)
        # reconstruction shape: (batch, seq_length, output_size)
        return reconstruction


class LSTMAutoencoder(nn.Module):
    """Complete LSTM Autoencoder."""
    
    def __init__(self, input_size=1, hidden_size=32, seq_length=50, num_layers=1):
        super(LSTMAutoencoder, self).__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers)
        self.decoder = LSTMDecoder(hidden_size, input_size, seq_length, num_layers)
    
    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction