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

## Results for float

|Op|Sizes|Out ULP|Margin|Grad A ULP|Margin|Grad B ULP|Margin|Status|
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
|Add|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|40|2519.970989227295|PASS|
|Add|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|380|31.46170735359192|PASS|
|Add|`[100, 1, 32],[1, 100, 1]`|0|exact|15360|82.80762434005737|644|3111.6553896949404|PASS|
|Sub|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|40|2519.970989227295|PASS|
|Sub|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|380|31.46170735359192|PASS|
|Sub|`[100, 1, 32],[1, 100, 1]`|0|exact|15360|82.80762434005737|644|3111.6553896949404|PASS|
|Mul|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|11|1319.5844256083171|PASS|
|Mul|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|96|33.09234833717346|PASS|
|Mul|`[100, 1, 32],[1, 100, 1]`|0|exact|18432|88.59104021390279|542|4305.254709516253|PASS|
|Matmul|`[1, 4, 5],[1, 5, 2]`|0|exact|0|exact|0|exact|PASS|
|Matmul|`[3, 1024, 32],[3, 32, 2]`|0|exact|2210|2.577683210372925|0|exact|PASS|
|Matmul|`[1024, 4, 4],[1, 4, 4]`|0|exact|704|2.7213644981384277|208|7280.123697916667|PASS|
|Sum|`[1, 2, 20, 3],[1, 2]`|6|99.2928695678711|0|exact|||PASS|
|Sum|`[1, 2, 20, 3],[1]`|0|exact|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[1, 2]`|23|1605.1058292388916|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[-1]`|16384|11.492959141731262|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[0, 1, 2, 3]`|8|46207.95645713806|2122728480|2.4316279122856477|||PASS|

## Results for double

|Op|Sizes|Out ULP|Margin|Grad A ULP|Margin|Grad B ULP|Margin|Status|
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
|Add|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|9|1033.468578267374|PASS|
|Add|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|1920|44.00558858933263|PASS|
|Add|`[100, 1, 32],[1, 100, 1]`|0|exact|3584|80.3390237897832|326|4664.945487639038|PASS|
|Sub|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|9|1033.468578267374|PASS|
|Sub|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|1920|44.00558858933263|PASS|
|Sub|`[100, 1, 32],[1, 100, 1]`|0|exact|3584|80.3390237897832|326|4664.945487639038|PASS|
|Mul|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|20|1276.885039278093|PASS|
|Mul|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|512|69.1257996508324|PASS|
|Mul|`[100, 1, 32],[1, 100, 1]`|0|exact|1536|68.62571473971678|1376|4136.950325686951|PASS|
|Matmul|`[1, 4, 5],[1, 5, 2]`|0|exact|0|exact|0|exact|PASS|
|Matmul|`[3, 1024, 32],[3, 32, 2]`|0|exact|37599|5.502199827595874|0|exact|PASS|
|Matmul|`[1024, 4, 4],[1, 4, 4]`|0|exact|1024|5.174737611720541|141|5083.386329161667|PASS|
|Sum|`[1, 2, 20, 3],[1, 2]`|32|52.00880443869429|0|exact|||PASS|
|Sum|`[1, 2, 20, 3],[1]`|0|exact|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[1, 2]`|384|1623.649995780264|0|exact|||PASS|
|Sum|`[1, 35, 20, 11],[-1]`|9219372448294271786|1.1452314865186854e-14|0|exact|||FAIL|
|Sum|`[1, 35, 20, 11],[0, 1, 2, 3]`|32|11665.510894288524|9216064668850193876|7.627541570094685e-09|||FAIL|
