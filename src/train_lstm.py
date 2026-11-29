
import os
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from lstm_autoencoder import LSTMAutoencoder


def train_lstm_autoencoder():

    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Device selection
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Load training and validation data
    print("\nLoading processed data...")

    X_train = np.load(
        "data/processed/X_train.npy"
    ).astype(np.float32)

    X_val = np.load(
        "data/processed/X_val.npy"
    ).astype(np.float32)

    print("Training data shape:", X_train.shape)
    print("Validation data shape:", X_val.shape)

    # Create datasets
    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    val_tensor = torch.tensor(X_val, dtype=torch.float32)

    train_dataset = TensorDataset(train_tensor, train_tensor)
    val_dataset = TensorDataset(val_tensor, val_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False
    )

    # Model
    model = LSTMAutoencoder(
        input_size=1,
        hidden_size=32,
        seq_length=50,
        num_layers=1
    ).to(device)

    print("\nModel architecture:")
    print(model)

    total_params = sum(
        p.numel() for p in model.parameters()
    )
    print("\nTotal parameters:", total_params)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Training configuration
    num_epochs = 50
    patience = 10

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    print("\nStarting training with validation...")
    
    for epoch in range(num_epochs):

        # Training phase
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            output = model(batch_x)
            loss = criterion(output, batch_y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)

        avg_train_loss = train_loss / len(train_dataset)

        # Validation phase
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for batch_x, batch_y in val_loader:

                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                output = model(batch_x)
                loss = criterion(output, batch_y)

                val_loss += loss.item() * batch_x.size(0)

        avg_val_loss = val_loss / len(val_dataset)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.6f} "
            f"Val Loss: {avg_val_loss:.6f}"
        )

        # Save best model based on validation loss
        if avg_val_loss < best_val_loss:

            best_val_loss = avg_val_loss
            epochs_without_improvement = 0

            os.makedirs("models", exist_ok=True)

            torch.save(
                model.state_dict(),
                "models/lstm_autoencoder.pth"
            )

            print("  Best model saved.")

        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:

            print(
                f"\nEarly stopping at epoch {epoch + 1}."
            )
            break

    # Save training history
    os.makedirs("outputs/results", exist_ok=True)

    np.save(
        "outputs/results/training_losses.npy",
        np.array(train_losses)
    )

    np.save(
        "outputs/results/validation_losses.npy",
        np.array(val_losses)
    )

    print("\nTraining completed.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Best model saved to models/lstm_autoencoder.pth")
    print("Training history saved to outputs/results/")


if __name__ == "__main__":
    train_lstm_autoencoder()
