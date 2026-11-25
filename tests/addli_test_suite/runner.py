import struct
import subprocess

import numpy as np
import torch


def test_add():
    return

def test_sub():
    return

def test_mul():
    return

def test_sum():
    return

print("TODO")
exit(1)

A_sizes = [3, 5, 4]
B_sizes = [3, 5, 1]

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

subprocess.run(["gcc", "-o", "test", "test.c", "-lm"])
subprocess.run(["./test", "input_a.bin", "input_b.bin"])

tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)

tensor_C = torch.add(tensor_A, tensor_B)

tensor_C.backward(torch.ones_like(tensor_C))

RTOL = 1e-05
ATOL = 1e-08

# TODO: collect all of this into a report.txt file

with open("output.bin", "rb") as f:
    ndims = struct.unpack("<i", f.read(4))[0]
    sizes = []
    for _ in range(ndims):
        sizes.append(struct.unpack("<H", f.read(2))[0])
    computed_values = torch.tensor(np.fromfile(f, dtype=np.float32).reshape(sizes))
    print("--------------Checking output--------------")
    print("Pure equality? ")
    print((computed_values == tensor_C).all().item())
    print(f"Floating rtol={RTOL} atol={ATOL}")
    print(torch.isclose(computed_values, tensor_C, rtol=1e-05, atol=1e-08).all().item())

with open("a_grad.bin", "rb") as f:
    ndims = struct.unpack("<i", f.read(4))[0]
    sizes = []
    for _ in range(ndims):
        sizes.append(struct.unpack("<H", f.read(2))[0])
    computed_grad = torch.tensor(np.fromfile(f, dtype=np.float32).reshape(sizes))
    print("----------------Checking grad wrt input A-----------------")
    print("Pure equality? ")
    print((computed_grad == tensor_A.grad).all().item())
    print(f"Floating rtol={RTOL} atol={ATOL}")
    print(torch.isclose(computed_grad, tensor_A.grad, rtol=1e-05, atol=1e-08).all().item())

with open("b_grad.bin", "rb") as f:
    ndims = struct.unpack("<i", f.read(4))[0]
    sizes = []
    for _ in range(ndims):
        sizes.append(struct.unpack("<H", f.read(2))[0])
    computed_grad = torch.tensor(np.fromfile(f, dtype=np.float32).reshape(sizes))
    print("----------------Checking grad wrt input B-----------------")
    print("Pure equality? ")
    print((computed_grad == tensor_B.grad).all().item())
    print(f"Floating rtol={RTOL} atol={ATOL}")
    print(torch.isclose(computed_grad, tensor_B.grad, rtol=1e-05, atol=1e-08).all().item())
