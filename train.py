import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import psutil
import csv
import os


# Config
BATCH_SIZES = [32, 64, 128, 256]
EPOCHS = 3
NUM_WORKERS = [0, 2, 4]
RESULTS_FILE = "results.csv"

DEVICE = torch.device("cpu")


# Simple CNN
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# Training Loop
def train(model, loader, optimizer, criterion):
    model.train()

    start = time.time()

    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    end = time.time()

    return end - start


# Main Benchmark
def main():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    # Prepare CSV
    write_header = not os.path.exists(RESULTS_FILE)

    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow([
                "batch_size",
                "num_workers",
                "epoch_time_sec",
                "cpu_percent",
                "memory_mb"
            ])

        for batch in BATCH_SIZES:
            for workers in NUM_WORKERS:

                loader = DataLoader(
                    dataset,
                    batch_size=batch,
                    shuffle=True,
                    num_workers=workers,
                    pin_memory=True
                )

                model = SimpleCNN().to(DEVICE)
                optimizer = optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.CrossEntropyLoss()

                process = psutil.Process()

                print(f"\nRunning: batch={batch}, workers={workers}")

                cpu_before = process.cpu_percent(interval=None)
                mem_before = process.memory_info().rss / 1024 / 1024

                total_time = 0

                for _ in range(EPOCHS):
                    t = train(model, loader, optimizer, criterion)
                    total_time += t

                cpu_after = process.cpu_percent(interval=None)
                mem_after = process.memory_info().rss / 1024 / 1024

                avg_time = total_time / EPOCHS
                cpu_usage = (cpu_before + cpu_after) / 2
                mem_usage = mem_after - mem_before

                print(f"Avg Epoch Time: {avg_time:.2f}s")

                writer.writerow([
                    batch,
                    workers,
                    round(avg_time, 3),
                    round(cpu_usage, 2),
                    round(mem_usage, 2)
                ])


if __name__ == "__main__":
    main()
