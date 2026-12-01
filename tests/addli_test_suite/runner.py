import os
import struct
import subprocess

import numpy as np
import torch


def write_ndarray_to_bin(arr, filename):
    with open(filename, "wb") as f:
        f.write(struct.pack("i", arr.ndim))
        f.write(struct.pack(f"{arr.ndim}H", *list(arr.shape)))
        np.ascontiguousarray(arr).tofile(f)


def read_ndarray_from_bin(filename):
    with open(filename, "rb") as f:
        ndims = struct.unpack("i", f.read(4))[0]
        sizes = []
        for _ in range(ndims):
            sizes.append(struct.unpack("H", f.read(2))[0])

        return np.fromfile(f, dtype=np.float32).reshape(sizes)


def compile_test(test_name):
    return subprocess.run(
        [
            "gcc",
            "-o",
            f"build/{test_name}/{test_name}",
            f"src/{test_name}.c",
            "-lm"
        ],
        check=True
    )


def run_test(test_name, inputs):
    return subprocess.run(
        [
            f"./{test_name}",
            *inputs
        ],
        cwd=f"./build/{test_name}/",
        check=True
    )


def test_add(A_sizes, B_sizes):
    os.makedirs(f"build/test_add", exist_ok=True)

    rng = np.random.default_rng(73)
    A = rng.random(size=A_sizes, dtype=np.float32)
    B = rng.random(size=B_sizes, dtype=np.float32)

    write_ndarray_to_bin(A, "build/test_add/input_a.bin")
    write_ndarray_to_bin(B, "build/test_add/input_b.bin")

    compile_test("test_add")
    run_test("test_add", ["./input_a.bin", "./input_b.bin"])

    C_addli = read_ndarray_from_bin("build/test_add/output.bin")
    A_grad_addli = read_ndarray_from_bin("build/test_add/a_grad.bin")
    B_grad_addli = read_ndarray_from_bin("build/test_add/b_grad.bin")

    tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_C = torch.add(tensor_A, tensor_B)

    tensor_C.backward(torch.ones_like(tensor_C))

    check_match(tensor_C, torch.tensor(C_addli))
    check_match(tensor_A.grad, torch.tensor(A_grad_addli))
    check_match(tensor_B.grad, torch.tensor(B_grad_addli))


def test_sub():
    return

def test_mul():
    return

def test_sum():
    return

RTOL = 1e-05
ATOL = 1e-08

if __name__ == "__main__":
    test_add([3, 4, 5], [1, 4, 5])

