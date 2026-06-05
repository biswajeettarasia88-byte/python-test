import torch
import time

device = "cuda"

x = torch.randn(10000, 10000, device=device)
y = torch.randn(10000, 10000, device=device)

start = time.time()

for _ in range(20):
    z = torch.matmul(x, y)

torch.cuda.synchronize()

print("Time:", time.time() - start)