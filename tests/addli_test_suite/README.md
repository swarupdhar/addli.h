# addli_test_suite

Used to test all the forward and backward pass computations against pytorch
autodiff implementation on the cpu.

Input data is generated randomly. For non-scalar operations, we manually set
the final output gradient to a random tensor of the same shape of the output
and backpropagate that. As of right now, the tensor shapes are hardcoded so
that broadcasting is also tested.

The `runner.py` script compiles each of the `test_*.c` file in the `src`
directory, generates the necessary inputs for the tests, runs the binary,
compares the output with the corresponding pytorch operation and prints the
table below.

This uses `uv` to manage and run the python code. To run the tests either run
`uv run runner.py` or installing `numpy` and `torch` and running `python
runner.py` from this directory.

## Results

### Results for float

|Op|Sizes|Out ULP|Margin|Grad A ULP|Margin|Grad B ULP|Margin|Status|
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
|Add|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|40|2519.97099|PASS|
|Add|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|380|31.46171|PASS|
|Add|`[100, 1, 32],[1, 100, 1]`|0|exact|15360|82.80762|644|3111.65539|PASS|
|Sub|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|40|2519.97099|PASS|
|Sub|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|380|31.46171|PASS|
|Sub|`[100, 1, 32],[1, 100, 1]`|0|exact|15360|82.80762|644|3111.65539|PASS|
|Mul|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|11|1319.58443|PASS|
|Mul|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|96|33.09235|PASS|
|Mul|`[100, 1, 32],[1, 100, 1]`|0|exact|18432|88.59104|542|4305.25471|PASS|
|Matmul|`[1, 4, 5],[1, 5, 2]`|0|exact|0|exact|0|exact|PASS|
|Matmul|`[3, 1024, 32],[3, 32, 2]`|0|exact|2210|2.57768|0|exact|PASS|
|Matmul|`[1024, 4, 4],[1, 4, 4]`|0|exact|704|2.72136|208|7280.12370|PASS|
|Sum|`[1, 2, 20, 3],[1, 2]`|6|99.29287|0|exact|||PASS|
|Sum|`[1, 2, 20, 3],[1]`|0|exact|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[1, 2]`|23|1605.10583|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[-1]`|16384|11.49296|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[0, 1, 2, 3]`|8|46207.95646|0|exact|||PASS|

### Results for double

|Op|Sizes|Out ULP|Margin|Grad A ULP|Margin|Grad B ULP|Margin|Status|
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
|Add|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|9|1033.46858|PASS|
|Add|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|1920|44.00559|PASS|
|Add|`[100, 1, 32],[1, 100, 1]`|0|exact|3584|80.33902|326|4664.94549|PASS|
|Sub|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|9|1033.46858|PASS|
|Sub|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|1920|44.00559|PASS|
|Sub|`[100, 1, 32],[1, 100, 1]`|0|exact|3584|80.33902|326|4664.94549|PASS|
|Mul|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|20|1276.88504|PASS|
|Mul|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|512|69.12580|PASS|
|Mul|`[100, 1, 32],[1, 100, 1]`|0|exact|1536|68.62571|1376|4136.95033|PASS|
|Matmul|`[1, 4, 5],[1, 5, 2]`|0|exact|0|exact|0|exact|PASS|
|Matmul|`[3, 1024, 32],[3, 32, 2]`|0|exact|37599|5.50220|0|exact|PASS|
|Matmul|`[1024, 4, 4],[1, 4, 4]`|0|exact|1024|5.17474|141|5083.38633|PASS|
|Sum|`[1, 2, 20, 3],[1, 2]`|32|52.00880|0|exact|||PASS|
|Sum|`[1, 2, 20, 3],[1]`|0|exact|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[1, 2]`|384|1623.65000|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[-1]`|4096|16.93550|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[0, 1, 2, 3]`|32|11665.51089|0|exact|||PASS|
