# addli_test_suite

Used to test all the forward and backward pass computations against pytorch
autodiff implementation on the cpu.

Input data is generated randomly. For non-scalar operations, we manually set the
final output gradient to an all-ones tensor of the same shape of the output and
backpropagate that. As of right now, the tensor shapes are hardcoded so that
broadcasting is also tested.

The `runner.py` script compiles each of the `test_*.c` file in the `src`
directory, generates the necessary inputs for the tests, runs the binary,
compares the output with the corresponding pytorch operation and reports it by
appending the results to the end of this readme.

## Results

|Op | Sizes |Out ULP| Margin |Grad A | Margin | Grad B | Margin |Status|
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
|Add|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|4|94.06981766223907|PASS|
|Add|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|3|18.48538041114807|PASS|
|Add|`[100, 1, 32],[1, 100, 1]`|0|exact|8|22.963815927505493|28|182.7246802193778|PASS|
|Sub|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|4|94.06981766223907|PASS|
|Sub|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|3|18.48538041114807|PASS|
|Sub|`[100, 1, 32],[1, 100, 1]`|0|exact|8|22.963815927505493|28|182.7246802193778|PASS|
|Mul|`[30, 10, 5],[1, 1, 5]`|0|exact|0|exact|4|91.23530369997025|PASS|
|Mul|`[30, 100, 5],[1, 100, 5]`|0|exact|0|exact|3|20.294049382209778|PASS|
|Mul|`[100, 1, 32],[1, 100, 1]`|0|exact|7|25.9011994770595|35|147.21227974891661|PASS|
|Matmul|`[1, 4, 5],[1, 5, 2]`|0|exact|0|exact|0|exact|PASS|
|Matmul|`[3, 1024, 32],[3, 32, 2]`|0|exact|1|3.2172186374664307|0|exact|PASS|
|Matmul|`[1024, 4, 4],[1, 4, 4]`|0|exact|2|3.742708206176758|30|0.0003975996554925524|FAIL|
