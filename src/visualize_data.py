from datasets import load_dataset
import matplotlib.pyplot as plt

print("Loading NASA SMAP P-1 Dataset...")

dataset = load_dataset(
    "appleparan/telemanom",
    name="P-1"
)

train_df = dataset["train"].to_pandas()

plt.figure(figsize=(14, 5))

plt.plot(
    train_df["timestep"],
    train_df["value"],
    linewidth=1
)

plt.title("NASA SMAP P-1 - Spacecraft Telemetry")
plt.xlabel("Timestep")
plt.ylabel("Telemetry Value")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/figures/smap_p1_telemetry.png",
    dpi=150
)

plt.show()

print("Graph saved successfully!")