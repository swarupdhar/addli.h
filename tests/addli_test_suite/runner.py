import os
import struct
import subprocess

import numpy as np
import torch



SEED = 5
DTYPE = "double"

if DTYPE == "float":
    NPDTYPE = np.float32
    TDTYPE = torch.float32
elif DTYPE == "double":
    NPDTYPE = np.float64
    TDTYPE = torch.float64
else:
    print("Floating point data type not set / not recognized")
    exit(1)


def write_ndarray_to_bin(arr, filename):
    with open(filename, "wb") as f:
        f.write(struct.pack("i", arr.ndim))
        f.write(struct.pack(f"{arr.ndim}H", *list(arr.shape)))
        np.ascontiguousarray(arr).tofile(f)


def read_ndarray_from_bin(filename):
    with open(filename, "rb") as f:
        ndims = struct.unpack("i", f.read(4))[0]
        if ndims == 0:
            return np.fromfile(f, dtype=NPDTYPE)
        sizes = []
        for _ in range(ndims):
            sizes.append(struct.unpack("H", f.read(2))[0])

        return np.fromfile(f, dtype=NPDTYPE).reshape(sizes)


def compile_test(test_name):
    return subprocess.run(
        [
            "gcc",
            f"-DAddli_FloatType={DTYPE}",
            "-o",
            f"build/{test_name}/{test_name}",
            f"src/{test_name}.c",
            "-lm",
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


def float_to_ulp(x, dtype, nbits):
    int_repr = x.contiguous().view(dtype)
    mask = (1 << (nbits - 1)) - 1
    return torch.where(int_repr < 0, -(int_repr & mask), int_repr)


def tol(mag, n_terms, dtype):
    with torch.no_grad():
        return n_terms * torch.finfo(dtype).eps * mag.abs().max().item()


tol_pointwise = lambda ref, n=2: tol(ref, n, ref.dtype)

tol_transcendental = lambda ref, n=4: tol(ref, n, ref.dtype)

def tol_sum(x, dim):
    with torch.no_grad():
        N = x.shape[dim] if isinstance(dim, int) else int(np.prod([x.shape[d] for d in dim]))
        return tol(x.abs().sum(dim=dim), N, x.dtype)

def tol_mean(x, dim):
    return tol_sum(x, dim) / (x.shape[dim] if isinstance(dim, int) else 1)

def tol_elementwise_grad(terms, reduce_to, n_term=1):
    with torch.no_grad():
        dims = _reduced_dims(terms.shape, reduce_to)
        N = 1
        for d in dims:
            N *= terms.shape[d]
        mag = terms.abs().sum(dim=dims) if dims else terms.abs()
        return (N + n_term) * torch.finfo(terms.dtype).eps * mag.max().item()

def _reduced_dims(full_shape, operand_shape):
    """Dims summed away when a broadcast gradient folds back to its operand's shape."""
    extra = len(full_shape) - len(operand_shape)
    dims  = list(range(extra))
    for i, (f, o) in enumerate(zip(full_shape[extra:], operand_shape)):
        if o == 1 and f != 1:
            dims.append(extra + i)
    return dims


def tol_matmul(X, Y, reduce_to=None):
    """Tolerance for X @ Y, optionally summed back to reduce_to's shape."""
    with torch.no_grad():
        mag = X.abs() @ Y.abs()
        n   = X.shape[-1]
        if reduce_to is not None:
            dims = _reduced_dims(mag.shape, reduce_to)
            if dims:
                for d in dims:
                    n *= mag.shape[d]
                mag = mag.sum(dim=dims)
        return n * torch.finfo(X.dtype).eps * mag.max().item()


def compare(ref_tensor, test_tensor, tolerance):
    with torch.no_grad():
        abs_error = (ref_tensor.double() - test_tensor.double()).abs()
        max_abs_error = float(abs_error.max())

        dtype = torch.int32 if TDTYPE == torch.float32 else torch.int64
        nbits = 32 if TDTYPE == torch.float32 else 64
        ulp_dist = torch.abs(torch.sub(float_to_ulp(ref_tensor, dtype, nbits).to(torch.int64),
                                       float_to_ulp(test_tensor, dtype, nbits).to(torch.int64)))

        return {
            "max_abs_error": max_abs_error,
            "max_ulp": int(ulp_dist.max()),
            "margin": (tolerance / max_abs_error) if max_abs_error > 0 else float("inf"),
            "n_over_tol": int((abs_error > tolerance).sum()),
            "n_total": abs_error.numel(),
            "pass": (max_abs_error <= tolerance)
        }

def report_summary_line_md(test_name, sizes, res_out, res_grad_a, res_grad_b):
    sizes_str = f"`{sizes[0]},{sizes[1]}`" if len(sizes) == 2 else f"`{sizes[0]}`"

    def margin_str(margin):
        return f"{margin}" if margin != float("inf") else "exact"

    return (f"|{test_name}|{sizes_str}" +
            f"|{res_out["max_ulp"]}|{margin_str(res_out["margin"])}" +
            (f"|{res_grad_a["max_ulp"]}|{margin_str(res_grad_a["margin"])}" if res_grad_a else "||") +
            (f"|{res_grad_b["max_ulp"]}|{margin_str(res_grad_b["margin"])}" if res_grad_b else "||") +
            ("|PASS|" if all([res_out["pass"], res_grad_a["pass"] if res_grad_a else True, res_grad_b["pass"] if res_grad_b else True]) else "|FAIL|"))


def test_add(A_sizes, B_sizes):
    os.makedirs(f"build/test_add", exist_ok=True)

    rng = np.random.default_rng(SEED)
    A = rng.standard_normal(size=A_sizes, dtype=NPDTYPE)
    B = rng.standard_normal(size=B_sizes, dtype=NPDTYPE)
    G = rng.standard_normal(size=(A + B).shape, dtype=NPDTYPE)

    write_ndarray_to_bin(A, "build/test_add/input_a.bin")
    write_ndarray_to_bin(B, "build/test_add/input_b.bin")
    write_ndarray_to_bin(G, "build/test_add/input_g.bin")

    compile_test("test_add")
    run_test("test_add", ["./input_a.bin", "./input_b.bin", "./input_g.bin"])

    C_addli = torch.tensor(read_ndarray_from_bin("build/test_add/output.bin"), dtype=TDTYPE)
    A_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_add/a_grad.bin"), dtype=TDTYPE)
    B_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_add/b_grad.bin"), dtype=TDTYPE)

    tensor_A = torch.tensor(A, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_C = torch.add(tensor_A, tensor_B)
    tensor_G = torch.tensor(G ,dtype=TDTYPE, device="cpu", requires_grad=False)

    tensor_C.backward(tensor_G)

    print(report_summary_line_md("Add",
                                 [A_sizes, B_sizes],
                                 compare(tensor_C, C_addli, tol_pointwise(tensor_C)),
                                 compare(tensor_A.grad,
                                         A_grad_addli,
                                         tol_elementwise_grad(tensor_G, tensor_A.shape, n_term=0)),
                                 compare(tensor_B.grad,
                                         B_grad_addli,
                                         tol_elementwise_grad(tensor_G, tensor_B.shape, n_term=0))))


def test_sub(A_sizes, B_sizes):
    os.makedirs(f"build/test_sub", exist_ok=True)

    rng = np.random.default_rng(SEED)
    A = rng.standard_normal(size=A_sizes, dtype=NPDTYPE)
    B = rng.standard_normal(size=B_sizes, dtype=NPDTYPE)
    G = rng.standard_normal(size=(A - B).shape, dtype=NPDTYPE)

    write_ndarray_to_bin(A, "build/test_sub/input_a.bin")
    write_ndarray_to_bin(B, "build/test_sub/input_b.bin")
    write_ndarray_to_bin(G, "build/test_sub/input_g.bin")

    compile_test("test_sub")
    run_test("test_sub", ["./input_a.bin", "./input_b.bin", "./input_g.bin"])

    C_addli = torch.tensor(read_ndarray_from_bin("build/test_sub/output.bin"), dtype=TDTYPE)
    A_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_sub/a_grad.bin"), dtype=TDTYPE)
    B_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_sub/b_grad.bin"), dtype=TDTYPE)

    tensor_A = torch.tensor(A, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_C = torch.sub(tensor_A, tensor_B)
    tensor_G = torch.tensor(G ,dtype=TDTYPE, device="cpu", requires_grad=False)

    tensor_C.backward(tensor_G)

    print(report_summary_line_md("Sub",
                                 [A_sizes, B_sizes],
                                 compare(tensor_C, C_addli, tol_pointwise(tensor_C)),
                                 compare(tensor_A.grad,
                                         A_grad_addli,
                                         tol_elementwise_grad(tensor_G, tensor_A.shape, n_term=0)),
                                 compare(tensor_B.grad,
                                         B_grad_addli,
                                         tol_elementwise_grad(tensor_G, tensor_B.shape, n_term=0))))


def test_mul(A_sizes, B_sizes):
    os.makedirs(f"build/test_mul", exist_ok=True)

    rng = np.random.default_rng(SEED)
    A = rng.standard_normal(size=A_sizes, dtype=NPDTYPE)
    B = rng.standard_normal(size=B_sizes, dtype=NPDTYPE)
    G = rng.standard_normal(size=(A * B).shape, dtype=NPDTYPE)

    write_ndarray_to_bin(A, "build/test_mul/input_a.bin")
    write_ndarray_to_bin(B, "build/test_mul/input_b.bin")
    write_ndarray_to_bin(G, "build/test_mul/input_g.bin")

    compile_test("test_mul")
    run_test("test_mul", ["./input_a.bin", "./input_b.bin", "./input_g.bin"])

    C_addli = torch.tensor(read_ndarray_from_bin("build/test_mul/output.bin"), dtype=TDTYPE)
    A_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_mul/a_grad.bin"), dtype=TDTYPE)
    B_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_mul/b_grad.bin"), dtype=TDTYPE)

    tensor_A = torch.tensor(A, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_C = torch.mul(tensor_A, tensor_B)
    tensor_G = torch.tensor(G ,dtype=TDTYPE, device="cpu", requires_grad=False)

    tensor_C.backward(tensor_G)

    print(report_summary_line_md("Mul",
                                 [A_sizes, B_sizes],
                                 compare(tensor_C, C_addli, tol_pointwise(tensor_C)),
                                 compare(tensor_A.grad,
                                         A_grad_addli,
                                         tol_elementwise_grad(tensor_G * tensor_B,
                                                              tensor_A.shape,
                                                              n_term=1)),
                                 compare(tensor_B.grad,
                                         B_grad_addli,
                                         tol_elementwise_grad(tensor_G * tensor_A,
                                                              tensor_B.shape,
                                                              n_term=1))))

def test_matmul(A_sizes, B_sizes):
    os.makedirs(f"build/test_matmul", exist_ok=True)

    rng = np.random.default_rng(SEED)
    A = rng.standard_normal(size=A_sizes, dtype=NPDTYPE)
    B = rng.standard_normal(size=B_sizes, dtype=NPDTYPE)
    G = rng.standard_normal(size=(A @ B).shape, dtype=NPDTYPE)

    write_ndarray_to_bin(A, "build/test_matmul/input_a.bin")
    write_ndarray_to_bin(B, "build/test_matmul/input_b.bin")
    write_ndarray_to_bin(G, "build/test_matmul/input_g.bin")

    compile_test("test_matmul")
    run_test("test_matmul", ["./input_a.bin", "./input_b.bin", "./input_g.bin"])

    C_addli = torch.tensor(read_ndarray_from_bin("build/test_matmul/output.bin"), dtype=TDTYPE)
    A_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_matmul/a_grad.bin"), dtype=TDTYPE)
    B_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_matmul/b_grad.bin"), dtype=TDTYPE)

    tensor_A = torch.tensor(A, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_B = torch.tensor(B, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_C = torch.matmul(tensor_A, tensor_B)
    tensor_G = torch.tensor(G ,dtype=TDTYPE, device="cpu", requires_grad=False)

    tensor_C.backward(tensor_G)

    print(report_summary_line_md("Matmul",
                                 [A_sizes, B_sizes],
                                 compare(tensor_C, C_addli, tol_matmul(tensor_A, tensor_B)),
                                 compare(tensor_A.grad, A_grad_addli, tol_matmul(tensor_G,
                                                                                 tensor_B.mT,
                                                                                 reduce_to=tensor_A.shape)),
                                 compare(tensor_B.grad, B_grad_addli, tol_matmul(tensor_A.mT,
                                                                                 tensor_G,
                                                                                 reduce_to=tensor_B.shape))))


def test_sum(A_sizes, dims, keep_dims):
    os.makedirs("build/test_sum", exist_ok=True)

    rng = np.random.default_rng(SEED)
    A = rng.standard_normal(size=A_sizes, dtype=NPDTYPE)
    G = rng.standard_normal(size=(np.sum(A, axis=tuple(dims), keepdims=keep_dims)).shape, dtype=NPDTYPE)

    write_ndarray_to_bin(A, "build/test_sum/input_a.bin")
    write_ndarray_to_bin(G, "build/test_sum/input_g.bin")

    with open("build/test_sum/input_b.bin", "wb") as f:
        f.write(struct.pack("i", len(dims)))
        f.write(struct.pack(f"{len(dims)}i", *dims))
        f.write(struct.pack("i", 1 if keep_dims else 0))

    compile_test("test_sum")
    run_test("test_sum", ["./input_a.bin", "./input_b.bin", "input_g.bin"])

    tensor_A = torch.tensor(A, dtype=TDTYPE, device="cpu", requires_grad=True)
    tensor_C = torch.sum(tensor_A, dim=dims, keepdim=keep_dims)
    tensor_G = torch.tensor(G, dtype=TDTYPE, device="cpu", requires_grad=False)

    tensor_C.backward(tensor_G)

    C_addli = torch.tensor(read_ndarray_from_bin("build/test_sum/output.bin"), dtype=TDTYPE)
    A_grad_addli = torch.tensor(read_ndarray_from_bin("build/test_sum/a_grad.bin"), dtype=TDTYPE)

    print(tensor_C)
    print(C_addli)

    print(report_summary_line_md("Sum",
                                 [A_sizes, dims],
                                 compare(tensor_C, C_addli, tol_sum(tensor_A, dims)),
                                 compare(tensor_A.grad, A_grad_addli, tol_sum(tensor_A.grad, dims)),
                                 None))



if __name__ == "__main__":
    print()
    print(f"## Results for {DTYPE}")
    print()
    print("|Op|Sizes|Out ULP|Margin|Grad A ULP|Margin|Grad B ULP|Margin|Status|")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    # --------------------------------------------------------------------------
    test_add([30, 10, 5], [1, 1, 5])
    test_add([30, 100, 5], [1, 100, 5])
    test_add([100, 1, 32], [1, 100, 1])

    # --------------------------------------------------------------------------
    test_sub([30, 10, 5], [1, 1, 5])
    test_sub([30, 100, 5], [1, 100, 5])
    test_sub([100, 1, 32], [1, 100, 1])

    # --------------------------------------------------------------------------
    test_mul([30, 10, 5], [1, 1, 5])
    test_mul([30, 100, 5], [1, 100, 5])
    test_mul([100, 1, 32], [1, 100, 1])

    # --------------------------------------------------------------------------
    test_matmul([1, 4, 5], [1, 5, 2])
    test_matmul([3, 1024, 32], [3, 32, 2])
    test_matmul([1024, 4, 4], [1, 4, 4])
    
    # --------------------------------------------------------------------------
    test_sum([1, 2, 20, 3], [1, 2], False)
    test_sum([1, 2, 20, 3], [1], False)
    test_sum([1, 35, 20, 11], [1, 2], False)
    test_sum([1, 35, 20, 11], [-1], False)
    test_sum([1, 35, 20, 11], [0, 1, 2, 3], False)

