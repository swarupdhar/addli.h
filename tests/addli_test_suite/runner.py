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


def check_match(tensor_a, tensor_b):
    results = { "exact": False, "atol": None, "rtol": None }

    if (tensor_a == tensor_b).all().item():
        results["exact"] = True
        return results

    diff = torch.abs(tensor_a - tensor_b)
    results["atol"] = torch.max(diff).item()

    non_zero_mask = torch.abs(tensor_b) > 0
    results["rtol"] = torch.max(diff[non_zero_mask] / torch.abs(tensor_b)[non_zero_mask]).item() if torch.any(non_zero_mask) else 0.0

    return results


def write_result_to_readme(test_name, out_results, grad_a_results, grad_b_results):
    with open("README.md", "a") as f:
        f.write("\n")
        f.write(f"- {test_name}\n")
        if out_results["exact"]:
            f.write("  Output: Matches exactly\n")
        else:
            f.write(f"  Output: {out_results}\n")
        if grad_a_results:
            if grad_a_results["exact"]:
                f.write("  Gradients (input A): Matches exactly\n")
            else:
                f.write(f"  Gradients (input A): {grad_a_results}\n")
        if grad_b_results:
            if grad_b_results["exact"]:
                f.write("  Gradients (input B): Matches exactly\n")
            else:
                f.write(f"  Gradients (input B): {grad_b_results}\n")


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

    write_result_to_readme("Add",
                           check_match(tensor_C, torch.tensor(C_addli)),
                           check_match(tensor_A.grad, torch.tensor(A_grad_addli)),
                           check_match(tensor_B.grad, torch.tensor(B_grad_addli)))


def test_sub(A_sizes, B_sizes):
    os.makedirs(f"build/test_sub", exist_ok=True)

    rng = np.random.default_rng(73)
    A = rng.random(size=A_sizes, dtype=np.float32)
    B = rng.random(size=B_sizes, dtype=np.float32)

    write_ndarray_to_bin(A, "build/test_sub/input_a.bin")
    write_ndarray_to_bin(B, "build/test_sub/input_b.bin")

    compile_test("test_sub")
    run_test("test_sub", ["./input_a.bin", "./input_b.bin"])

    C_addli = read_ndarray_from_bin("build/test_sub/output.bin")
    A_grad_addli = read_ndarray_from_bin("build/test_sub/a_grad.bin")
    B_grad_addli = read_ndarray_from_bin("build/test_sub/b_grad.bin")

    tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_C = torch.sub(tensor_A, tensor_B)

    tensor_C.backward(torch.ones_like(tensor_C))

    write_result_to_readme("Sub",
                           check_match(tensor_C, torch.tensor(C_addli)),
                           check_match(tensor_A.grad, torch.tensor(A_grad_addli)),
                           check_match(tensor_B.grad, torch.tensor(B_grad_addli)))


def test_mul(A_sizes, B_sizes):
    os.makedirs(f"build/test_mul", exist_ok=True)

    rng = np.random.default_rng(73)
    A = rng.random(size=A_sizes, dtype=np.float32)
    B = rng.random(size=B_sizes, dtype=np.float32)

    write_ndarray_to_bin(A, "build/test_mul/input_a.bin")
    write_ndarray_to_bin(B, "build/test_mul/input_b.bin")

    compile_test("test_mul")
    run_test("test_mul", ["./input_a.bin", "./input_b.bin"])

    C_addli = read_ndarray_from_bin("build/test_mul/output.bin")
    A_grad_addli = read_ndarray_from_bin("build/test_mul/a_grad.bin")
    B_grad_addli = read_ndarray_from_bin("build/test_mul/b_grad.bin")

    tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_C = torch.mul(tensor_A, tensor_B)

    tensor_C.backward(torch.ones_like(tensor_C))

    write_result_to_readme("Mul",
                           check_match(tensor_C, torch.tensor(C_addli)),
                           check_match(tensor_A.grad, torch.tensor(A_grad_addli)),
                           check_match(tensor_B.grad, torch.tensor(B_grad_addli)))


def test_matmul(A_sizes, B_sizes):
    os.makedirs(f"build/test_matmul", exist_ok=True)

    rng = np.random.default_rng(73)
    A = rng.random(size=A_sizes, dtype=np.float32)
    B = rng.random(size=B_sizes, dtype=np.float32)

    write_ndarray_to_bin(A, "build/test_matmul/input_a.bin")
    write_ndarray_to_bin(B, "build/test_matmul/input_b.bin")

    compile_test("test_matmul")
    run_test("test_matmul", ["./input_a.bin", "./input_b.bin"])

    C_addli = read_ndarray_from_bin("build/test_matmul/output.bin")
    A_grad_addli = read_ndarray_from_bin("build/test_matmul/a_grad.bin")
    B_grad_addli = read_ndarray_from_bin("build/test_matmul/b_grad.bin")

    tensor_A = torch.tensor(A, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=torch.float32, device="cpu", requires_grad=True)
    tensor_C = torch.matmul(tensor_A, tensor_B)

    tensor_C.backward(torch.ones_like(tensor_C))

    write_result_to_readme("Matmul",
                           check_match(tensor_C, torch.tensor(C_addli)),
                           check_match(tensor_A.grad, torch.tensor(A_grad_addli)),
                           check_match(tensor_B.grad, torch.tensor(B_grad_addli)))


def test_sum():
    return



if __name__ == "__main__":
    test_add([3, 4, 5], [1, 4, 5])
    test_sub([3, 4, 5], [1, 4, 5])
    test_mul([3, 4, 5], [1, 4, 5])
    test_matmul([3, 4, 5], [1, 5, 2])

