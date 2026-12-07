# ADDLI - Automatic Differentiation & Deep Learning Implementation

An automatic differentiation library in C99 written from scratch by hand. Note
this library is in its infancy. New functionality is being added and API is
subject to change. Is currently under going testing and internals are likely to
change.

## Features

- STB style single header file libray
- Zero external dependencies other than the standard c library and `libm` for
  `exp` function (subject to change in the future)
- Implements most common nd-tensor operations needed for deep learning
  algorithms with automatic gradients

## Design Decisions

Currently the library assumes most functions are being passed correct and
appropriate data and thus there isn't a lot of parameter checking. To enable
whatever little runtime checking there is, make sure to define
`Addli_EnableChecks` when including the libray.

Uses Data Oriented Design principles to implement memory management strategies.
Structures do not store pointer to sibling / parent elements but rather an
integer index in the dynamic array list.

Data for each operation lives in a float arena buffer and persistent data like
weights, biases or input data lives in separate float buffer.

## Current Configurable Options

- Define `Addli_BuildShared` when building a shared library and define
  `Addli_UseShared` when using it from shared library
- If you want functions to have static scope define `Addli_Fn` to `static`
- For custom `calloc`, `realloc` functions define the appropriate macros
  `Addli_Calloc`, `Addli_Realloc`, `Addli_Free`
- Define `Addli_EnableChecks` for enabling runtime checking in internal functions
- Define `ADDLI_MAX_NUM_DIMS` to a number to set the maximum number of
  allowable tensor dimensions. Currently set to `8`. Note: structs will store
  these on the stack and so increasing this will take up more stack space. But
  if you already know all your tensors have fewer dimensions you can lower this
  number to save a bit of stack space
- Define `ADDLI_TENSOR_ARRAY_INIT_CAP` to a number if you want to change the
  initial capacity of dynamic tensor array
- Define `ADDLI_FLOAT_ARRAY_INIT_CAP` to a number if you want to change the
  initial capacity of dynamic float arrays

## Todo

- [ ] FIXME: There's a bug in matmul backward pass
- [ ] FEAT: Add a way load big chunck of data into the `param_data` array and
  then have a way to index into it as a view in "batch_size" chuncks. This way
  we won't have to create multiple input tensors over and over again -> maybe
  add a way to slice / view an existing tensor rather than just reshape
