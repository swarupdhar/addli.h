# addli_test_suite

Used to test all the forward and backward pass computations against pytorch
autodiff implementation on the cpu.

Input data is generated randomly. For non-scalar operations, we manually set the
final output gradient to an all-ones tensor of the same shape of the output and
backpropagate that. As of right now, the tensor shapes are hardcoded so that
broadcasting is also tested.

The `runner.py` script compiles each of the `test_*.c` file in the `src`
directory, generates the necessary inputs for the tests, runs the binary,
compares the output with the corresponding pytorch operation and reports it.

# TODO

- [ ] Report the results from the tests in a report.txt file and aggregate the
  results here
- [ ] Add a command line param to `run.py` so that we can specify input shapes

# Results

- [ ] Addition: PASSED
- [ ] Subtraction: PASSED
- [ ] Elementwise multiplication: PASSED
