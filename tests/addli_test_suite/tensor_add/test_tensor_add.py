import subprocess

import numpy as np


rng = np.random.default_rng()

A_ndims = [2]
A_sizes = [10, 12]

B_ndims = [3]
B_sizes = [10, 1, 12]

A = rng.random(size=A_sizes, dtype=np.float32)
B = rng.random(size=B_sizes, dtype=np.float32)

with open("input_a.bin", "wb") as f:
    np.array(A_ndims, dtype=np.int32).tofile(f)
    np.array(A_sizes, dtype=np.int32).tofile(f)
    A.tofile(f)

with open("input_b.bin", "wb") as f:
    np.array(B_ndims, dtype=np.int32).tofile(f)
    np.array(B_sizes, dtype=np.int32).tofile(f)
    B.tofile(f)

subprocess.run([
    "gcc",
    "tensor_add.c",
    "-o",
    "tensor_add",
    "-std=c99",
    "-pedantic",
    "-lm",
    "-march=native"
])

subprocess.run(["./tensor_add", "input_a.bin", "input_b.bin"])

C = A + B

with open("output.bin", "rb") as f:
    ndims = int.from_bytes(f.read(4), byteorder='little', signed=False) 
    dims = []
    for _ in range(ndims):
        dims.append(int.from_bytes(f.read(4), byteorder='little', signed=False))

    out = np.fromfile(f, dtype=np.float32)
    out = out.reshape(dims)

print("EQUAL:", np.array_equal(C, out))

