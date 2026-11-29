import matplotlib.pyplot as plt
import numpy as np

def plot_training_loss():
    losses = np.load("outputs/results/training_losses.npy")
    
    plt.figure(figsize=(10, 6))
    plt.plot(losses, label='Training Loss', color='blue', linewidth=2)
    plt.title('LSTM Autoencoder Training Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("outputs/figures/training_loss_curve.png", dpi=150, bbox_inches='tight')
    print("Loss curve saved to outputs/figures/training_loss_curve.png")
    plt.show()

if __name__ == "__main__":
    plot_training_loss()