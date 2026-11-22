import struct
import numpy as np
import torch

A_sizes = [3, 5, 4]
B_sizes = [3, 5, 4]

rng = np.random.default_rng(73)


A = rng.random(size=A_sizes, dtype=np.float32)
B = rng.random(size=B_sizes, dtype=np.float32)

with open("input_a.bin", "wb") as f:
    f.write(struct.pack("<i", len(A_sizes)))
    f.write(struct.pack(f"<{len(A_sizes)}H", *A_sizes))
    A.tofile(f)

with open("input_b.bin", "wb") as f:
    f.write(struct.pack("<i", len(B_sizes)))
    f.write(struct.pack(f"<{len(B_sizes)}H", *B_sizes))
    B.tofile(f)

tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)

tensor_C = torch.add(tensor_A, tensor_B)

tensor_C.backward(torch.ones_like(tensor_C))

print(tensor_A.grad)
print(tensor_B.grad)
