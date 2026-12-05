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

- Add
  Output: Matches exactly
  Gradients (input A): Matches exactly
  Gradients (input B): Matches exactly

- Sub
  Output: Matches exactly
  Gradients (input A): Matches exactly
  Gradients (input B): Matches exactly

- Mul
  Output: Matches exactly
  Gradients (input A): Matches exactly
  Gradients (input B): Matches exactly

- Matmul
  Output: {'exact': False, 'atol': 1.2241930961608887, 'rtol': 3.1720099449157715}
  Gradients (input A): {'exact': False, 'atol': 13.473366737365723, 'rtol': 0.9660282731056213}
  Gradients (input B): {'exact': False, 'atol': 2.2822070121765137, 'rtol': 1.2933088541030884}
