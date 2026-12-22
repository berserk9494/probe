import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

# each sample is its own index, so the order of the batches can be read off directly
dataset = TensorDataset(torch.arange(16))
def get_batch_order():
    g = torch.Generator()
    g.manual_seed(123)

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        worker_init_fn=worker_init_fn,
        generator=g,
    )

    order = []
    for (idx,) in loader:
        order.extend(idx.tolist())
    return order

if __name__ == "__main__":
    order1 = get_batch_order()
    order2 = get_batch_order()

    print("order 1:", order1)
    print("order 2:", order2)
    print("same batch order:", order1 == order2)
