import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")

for workers in df["num_workers"].unique():

    subset = df[df["num_workers"] == workers]

    plt.plot(
        subset["batch_size"],
        subset["epoch_time_sec"],
        marker="o",
        label=f"workers={workers}"
    )

plt.xlabel("Batch Size")
plt.ylabel("Avg Epoch Time (sec)")
plt.title("CPU Training Performance vs Batch Size")

plt.legend()
plt.grid(True)

plt.savefig("performance.png")
plt.show()
