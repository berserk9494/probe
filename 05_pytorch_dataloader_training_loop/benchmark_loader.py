import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticDataset(Dataset):
    def __init__(self, n=10000, d=100):
        rng = np.random.default_rng(0)

        self.X = rng.normal(size=(n, d)).astype("float32")
        self.y = (rng.random(n) < 0.1).astype("int64")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])

        # Optional: simulate expensive loading
        time.sleep(0.001)
        return x, int(self.y[idx])


def benchmark(num_workers):
    dataset = SyntheticDataset()
    loader = DataLoader(dataset,batch_size=64,shuffle=True,num_workers=num_workers)

    start = time.perf_counter()
    n_samples = 0

    for xb, yb in loader:
        n_samples += len(xb)

    elapsed = time.perf_counter() - start
    print(f"workers={num_workers}: "f"{n_samples / elapsed:.1f} samples/s")


if __name__ == "__main__":
    for workers in [0, 2, 4]:
        benchmark(workers)