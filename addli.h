#ifndef ADDLI_H
#define ADDLI_H

#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#if defined(Addli_EnableAVX256)
#   include <immintrin.h>
#endif

#if defined(_MSC_VER)
#   include <intrin.h>
#endif


#if defined(Addli_BuildShared)
#   if defined(__GNUC__) || defined(__clang__)
#       define Addli_Api __attribute__((visibility("default")))
#   elif defined(_MSC_VER)
#       define Addli_Api __declspec(dllexport)
#   endif
#elif defined(Addli_UseShared)
#   if defined(__GNUC__) || defined(__clang__)
#       define Addli_Api __attribute__((visibility("default")))
#   elif defined(_MSC_VER)
#       define Addli_Api __declspec(dllimport)
#   endif
#else
#   define Addli_Api
#endif

#ifndef Addli_Fn
#   define Addli_Fn
#endif

#ifndef Addli_Calloc
#   define Addli_Calloc calloc
#endif

#ifndef Addli_Realloc
#   define Addli_Realloc realloc
#endif

#ifndef Addli_Free
#   define Addli_Free free
#endif

#if defined(__GNUC__) || defined(__clang__)
#   define Addli_PopCount __builtin_popcount
#elif defined(_MSC_VER)
#   define Addli_PopCount __popcnt
#endif

#define Addli__Xstr(a) #a
#define Addli__Str(a) Addli__Xstr(a)

#define Addli__Panic(str)                                                      \
    do {                                                                       \
        fprintf(stderr,                                                        \
                "[PANIC] "                                                     \
                Addli__Str(__FILE__) ":" Addli__Str(__LINE__) " "              \
                str "\n");                                                     \
        exit(-1);                                                              \
    } while (0)

#define Addli_Max(a, b) ((a) > (b) ? a : b)
#define Addli_Min(a, b) ((a) < (b) ? a : b)


#ifdef Addli_EnableChecks
#   define Addli__Check(...) __VA_ARGS__
#else
#   define Addli__Check(...)
#endif

#define Addli__TensorTypeList(X)                                               \
    X(Addli_Tensor_Parameter)                                                  \
    X(Addli_Tensor__Unary_Op_Start)                                            \
    X(Addli_Tensor_Transpose)                                                  \
    X(Addli_Tensor_Reshape)                                                    \
    X(Addli_Tensor_Sum)                                                        \
    X(Addli_Tensor_Relu)                                                       \
    X(Addli_Tensor_Pow)                                                        \
    X(Addli_Tensor_Exp)                                                        \
    X(Addli_Tensor__Binary_Op_Start)                                           \
    X(Addli_Tensor_Add)                                                        \
    X(Addli_Tensor_Sub)                                                        \
    X(Addli_Tensor_Elem_Mul)                                                   \
    X(Addli_Tensor_Mat_Mul)                                                    

#define Addli__TensorHasSecondParent(type) ((type) > Addli_Tensor__Binary_Op_Start)

#define X(op) op,
#if defined(__GNUC__) || defined(__clang__)
typedef enum {
    Addli__TensorTypeList(X)
} __attribute__((packed)) Addli_Tensor_Type;
#elif defined(_MSC_VER)
enum {
    Addli__TensorTypeList(X)
};
typedef uint8_t Addli_Tensor_Type;
#endif
#undef X

#define X(op) Addli__Str(op),
static const char *ADDLI_TENSOR_TYPE_AS_STR[] = {
    Addli__TensorTypeList(X)
};
#undef X

#ifndef ADDLI_MAX_NUM_DIMS
#   define ADDLI_MAX_NUM_DIMS 8
#endif

typedef struct {
    uint32_t          value;
    uint32_t          grad;
    uint16_t          sizes[ADDLI_MAX_NUM_DIMS];
    uint16_t          parents[2];
    Addli_Tensor_Type type;
    bool              requires_grad;
    uint8_t           ndims;
} Addli_Tensor;

#ifndef ADDLI_TENSOR_ARRAY_INIT_CAP
#   define ADDLI_TENSOR_ARRAY_INIT_CAP 64
#endif

typedef struct {
    Addli_Tensor *items;
    uint16_t     capacity;
    uint16_t     pos;
} Addli_Tensor_Array;

#if defined(Addli_UseDoublePrecision)
    typedef double Addli_Float;
#else
    typedef float Addli_Float;
#endif

#ifndef ADDLI_FLOAT_ARRAY_INIT_CAP
#   define ADDLI_FLOAT_ARRAY_INIT_CAP 128
#endif

typedef struct {
    Addli_Float *items;
    uint32_t    capacity;
    uint32_t    pos;
} Addli_Float_Array;

typedef struct {
    Addli_Tensor_Array graph;
    Addli_Float_Array  param_data;
    Addli_Float_Array  op_data;
    uint16_t           tensor_to_compute;
    uint16_t           *topo_ordering;
    uint16_t           nordered;
} Addli_Context;


typedef uint16_t Addli_Tensor_Id;

typedef struct {
    int      ndims;
    uint16_t sizes[ADDLI_MAX_NUM_DIMS];
} Addli_Tensor_Shape;


// ---------- Private function declarations --------------------------------------------------------
static Addli_Tensor_Id addli__push_tensor(Addli_Tensor_Array *arr,
                                          Addli_Tensor       t);

static uint32_t addli__reserve_float(Addli_Float_Array *arr,
                                     uint32_t          n);

static uint32_t addli__topo_sort(Addli_Tensor_Array *arr,
                                 Addli_Tensor_Id    start,
                                 Addli_Tensor_Id    result[static restrict arr->pos]);


// ---------- Tensor creation & operations ---------------------------------------------------------
Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_from_data(Addli_Context      *ctx,
                                                          uint32_t           n,
                                                          const Addli_Float  data[n],
                                                          Addli_Tensor_Shape shape,
                                                          bool requires_grad);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_zeros(Addli_Context      *ctx,
                                                      Addli_Tensor_Shape shape,
                                                      bool               req_grad);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_ones(Addli_Context      *ctx,
                                                     Addli_Tensor_Shape shape,
                                                     bool               req_grad);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_add(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_sub(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_mul(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_matmul(Addli_Context   *ctx,
                                                       Addli_Tensor_Id a,
                                                       Addli_Tensor_Id b);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_relu(Addli_Context   *ctx,
                                                     Addli_Tensor_Id a);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_pow(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a,
                                                    int16_t         pow);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_exp(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_transpose(Addli_Context   *ctx,
                                                          Addli_Tensor_Id a,
                                                          int             dim1,
                                                          int             dim2);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_reshape(Addli_Context   *ctx,
                                                        Addli_Tensor_Id a,
                                                        Addli_Tensor_Shape new_shape);

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_sum(Addli_Context   *ctx,
                                                    Addli_Tensor_Id a,
                                                    int             ndims,
                                                    const int       dims[ndims],
                                                    bool            keep_dims);

Addli_Fn Addli_Api void addli_set_param_value(Addli_Context     *ctx,
                                              Addli_Tensor_Id   t_id,
                                              const Addli_Float *data);

Addli_Fn Addli_Api void addli_tensor_compute(Addli_Context   *ctx,
                                             Addli_Tensor_Id t_id);

void addli_backward(Addli_Context *ctx);


// ---------- Utility functions --------------------------------------------------------------------
Addli_Fn Addli_Api uint32_t addli_numel(Addli_Context *ctx, Addli_Tensor_Id tid);

Addli_Fn Addli_Api void addli_print_graphviz(FILE* file,
                                             Addli_Context ctx);

#endif




#ifdef ADDLI_IMPLEMENTATION

// --------- internal tensor management function implementations -----------------------------------

static Addli_Tensor_Id addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor t) {
    if (!arr->items) {
        arr->capacity = ADDLI_TENSOR_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Tensor*) Addli_Calloc(arr->capacity, sizeof(Addli_Tensor));
        if(!arr->items) Addli__Panic("Could not allocate memory for tensor array.");
    }

    Addli__Check(
        if (arr->pos == UINT16_MAX) {
            Addli__Panic("Reached maximum number of tensors.");
        }
    );

    if (arr->pos >= arr->capacity) {
        Addli__Check(
            // if doubling capacity would overflow then make sure we get capped
            // at UINT16_MAX after doubling
            if (arr->capacity & 0x8000 != 0) arr->capacity = UINT16_MAX / 2;
        );
        arr->capacity *= 2;
        arr->items = (Addli_Tensor*) Addli_Realloc(arr->items,
                                                   arr->capacity * sizeof(Addli_Tensor));
        if(!arr->items) Addli__Panic("Could not allocate memory for tensor array.");
    }

    uint16_t pos = arr->pos++;
    arr->items[pos] = t;
    return pos;
}

static uint32_t addli__reserve_float(Addli_Float_Array *arr, uint32_t n) {
    if (!arr->items) {
        arr->capacity = ADDLI_FLOAT_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Float*) Addli_Calloc(arr->capacity, sizeof(Addli_Float));
        if (!arr->items) Addli__Panic("Could not allocate memory for float array.");
    }

    Addli__Check(
        if (arr->pos == UINT32_MAX || (uint64_t) arr->pos + (uint64_t) n > (uint64_t) UINT32_MAX)
            Addli__Panic("Reached maximum number of float elements.");
    );

    if ((uint64_t)arr->pos + (uint64_t)n >= (uint64_t)arr->capacity) {
        uint32_t capacity = arr->pos + n;

        // Round capacity up to the next power of 2 that holds pos + n
        // https://stackoverflow.com/a/466242
        // https://graphics.stanford.edu/%7Eseander/bithacks.html#RoundUpPowerOf2
        capacity--;
        capacity |= capacity >> 1;
        capacity |= capacity >> 2;
        capacity |= capacity >> 4;
        capacity |= capacity >> 8;
        capacity |= capacity >> 16;
        capacity++;

        // if going up would overflow just cap it at max
        arr->capacity = capacity? capacity : UINT32_MAX;
        arr->items = (Addli_Float*) Addli_Realloc(arr->items, arr->capacity * sizeof(Addli_Float));
        if (!arr->items) Addli__Panic("Could not allocate memory for float array.");
    }

    uint32_t pos = arr->pos;
    arr->pos += n;
    return pos;
}

static uint32_t addli__topo_sort(Addli_Tensor_Array *arr,
                                 Addli_Tensor_Id t_id,
                                 Addli_Tensor_Id result[arr->pos]) {
    Addli__Check(
        if (t_id >= arr->pos) Addli__Panic("Index out of bounds for topo_sort.");
    );

    bool *visited = (bool*) Addli_Calloc(arr->pos, sizeof(bool));
    if (!visited) Addli__Panic("Couldn't allocate memory :(");
    for (int i = 0; i < arr->pos; i++) {
        visited[i] = false;
    }

    uint32_t stack_count = 0;
    uint32_t result_idx = 0;

    stack_count++;
    result[arr->pos - stack_count] = t_id;
    while (stack_count) {
        t_id = result[arr->pos - stack_count];

        if (visited[t_id]) {
            result[result_idx++] = t_id;
            stack_count--;
            continue;
        }
        visited[t_id] = true;

        if (arr->items[t_id].type == Addli_Tensor_Parameter) {
            result[result_idx++] = t_id;
            stack_count--;
            continue;
        }

        if (!visited[arr->items[t_id].parents[0]]) {
            stack_count++;
            result[arr->pos - stack_count] = arr->items[t_id].parents[0];
        }

        if (Addli__TensorHasSecondParent(arr->items[t_id].type)) {
            if (!visited[arr->items[t_id].parents[1]]) {
                stack_count++;
                result[arr->pos - stack_count] = arr->items[t_id].parents[1];
            }
        }
    }

    Addli_Free(visited);
    return result_idx;
}

static inline void addli__copy_dim_sizes(Addli_Tensor *const restrict t_dest,
                                  const Addli_Tensor *const restrict t_src) {
    for (int d = 0; d < t_src->ndims; d++) {
        t_dest->sizes[d] = t_src->sizes[d];
    }
}

static void addli__broacast_dim_sizes_elem_wise(const Addli_Tensor *const restrict t_a,
                                                const Addli_Tensor *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    int d_a = t_a->ndims;
    int d_b = t_b->ndims;
    int d_r = Addli_Max(d_a, d_b);
    result->ndims = d_r;

    while (d_a && d_b) {
        if (t_a->sizes[d_a - 1] != t_b->sizes[d_b - 1] &&
            t_a->sizes[d_a - 1] != 1 &&
            t_b->sizes[d_b - 1] != 1) {
            Addli__Panic("Incompatible dimension sizes.");
        }
        result->sizes[d_r - 1] = Addli_Max(t_a->sizes[d_a - 1], t_b->sizes[d_b - 1]);
        d_a--;
        d_b--;
        d_r--;
    }

    while (d_a) {
        result->sizes[d_r - 1] = t_a->sizes[d_a - 1];
        d_a--;
        d_r--;
    }

    while (d_b) {
        result->sizes[d_r - 1] = t_a->sizes[d_b - 1];
        d_b--;
        d_r--;
    }
}

static void addli__broadcast_dim_sizes_mat_wise(const Addli_Tensor *const restrict t_a,
                                                const Addli_Tensor *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    int d_a = t_a->ndims;
    int d_b = t_b->ndims;
    int d_r = Addli_Max(d_a, d_b); 
    result->ndims = d_r;

    Addli__Check(
        if (t_a->sizes[d_a - 1] != t_b->sizes[d_b - 2]) Addli__Panic("Incompatible matrix sizes");
    );

    result->sizes[d_r - 2] = t_a->sizes[d_a - 2];
    result->sizes[d_r - 1] = t_b->sizes[d_b - 1];

    d_r -= 2;
    d_a -= 2;
    d_b -= 2;

    while (d_a && d_b) {
        if (t_a->sizes[d_a - 1] != t_b->sizes[d_b - 1] &&
            t_a->sizes[d_a - 1] != 1 &&
            t_b->sizes[d_b - 1] != 1) {
            Addli__Panic("Incompatible dimension sizes.");
        }
        result->sizes[d_r - 1] = Addli_Max(t_a->sizes[d_a - 1], t_b->sizes[d_b - 1]);
        d_a--;
        d_b--;
        d_r--;
    }

    while (d_a) {
        result->sizes[d_r - 1] = t_a->sizes[d_a - 1];
        d_a--;
        d_r--;
    }

    while (d_b) {
        result->sizes[d_r - 1] = t_a->sizes[d_b - 1];
        d_b--;
        d_r--;
    }
}

static inline uint32_t addli__calc_nelems(int ndims,
                                          uint16_t sizes[restrict static ndims]) {
    uint32_t nelems = 1;
    for (int d = 0; d < ndims; d++) nelems *= sizes[d];
    return nelems;
}

static inline void addli__calc_strides(int ndims,
                                       uint16_t sizes[restrict static ndims],
                                       int result_ndims,
                                       uint32_t result[restrict static result_ndims]) {
    Addli__Check(
        if (ndims > ADDLI_MAX_NUM_DIMS || result_ndims > ADDLI_MAX_NUM_DIMS)
            Addli__Panic("Cannot have tensors with dimension greater than "
                         Addli__Str(ADDLI_MAX_NUM_DIMS));
    );

    if (result_ndims == 0) return;

    uint32_t accum_stride = 1;

    while (ndims) {
        result[result_ndims - 1] = sizes[ndims - 1] == 1 || sizes[ndims - 1] == 0?
                                   0 :
                                   accum_stride;
        accum_stride *= sizes[ndims - 1];
        ndims --;
        result_ndims --;
    }

    while (result_ndims) {
        result[result_ndims - 1] = 0;
        result_ndims --;
    }
}


// ---------- internal tensor computation function implementations ---------------------------------

static inline void addli__compute_relu_on_slice(uint32_t n,
                                                const Addli_Float values[restrict static n],
                                                Addli_Float result[restrict static n]) {
    for (uint32_t i = 0; i < n; i++) {
        result[i] = Addli_Max(0, values[i]);
    }
}

static inline void addli__backward_relu_on_slice(uint32_t n,
                                                 const Addli_Float in_grads[restrict static n],
                                                 const Addli_Float values[restrict static n],
                                                 Addli_Float result[restrict static n]) {
    for (uint32_t i = 0; i < n; i++) {
        result[i] += values[i] > 0 ?
                     in_grads[i] :
                     0;
    }
}

// TODO: let's do our own exp implementation
static inline void addli__compute_exp_on_slice(uint32_t n,
                                               const Addli_Float values[restrict static n],
                                               Addli_Float result[restrict static n]) {
    for (uint32_t i = 0; i < n; i++) {
        result[i] = expf(values[i]);
    }
}

static inline void addli__backward_exp_on_slice(uint32_t n,
                                                const Addli_Float in_grads[restrict static n],
                                                const Addli_Float values[restrict static n],
                                                Addli_Float result[restrict static n]) {
    for (uint32_t i = 0; i < n; i++) {
        result[i] += in_grads[i] * values[i];
    }
}

static inline void addli__compute_pow_on_slice(uint32_t n,
                                               const Addli_Float values[restrict static n],
                                               int16_t exponent,
                                               Addli_Float result[restrict static n]) {
    for (uint32_t i = 0; i < n; i++) {
        int16_t power = exponent;
        Addli_Float base = values[i];
        Addli_Float pow_value = 1.0f;

        if (power < 0) {
            base = (1 / base);
            power = -power;
        }

        while (power > 0) {
            if (power & 1) pow_value *= base;

            base *= base;
            power >>= 1;
        }

        result[i] = pow_value;
    }
}

static inline void addli__backward_pow_on_slice(uint32_t n,
                                                const Addli_Float in_grads[restrict static n],
                                                const Addli_Float bases[restrict static n],
                                                int16_t exponent,
                                                Addli_Float result[restrict static n]) {
    if (exponent == 0) {
        for (uint32_t i = 0; i < n; i++) {
            result[i] = 0.0;
        }
        return;
    }
    else if (exponent == 1) {
        for (uint32_t i = 0; i < n; i++) {
            result[i] = 1.0;
        }
        return;
    }

    addli__compute_pow_on_slice(n, bases, exponent - 1, result);

    for (uint32_t i = 0; i < n; i++) {
        result[i] *= in_grads[i] * exponent;
    }
}

#ifdef Addli_EnableAVX256

static const int32_t ADDLI__LANE_MASK_TABLE[16] = {
    -1, -1, -1, -1, -1, -1, -1, -1,  0,  0,  0,  0,  0,  0,  0,  0
};

#   if defined(Addli_UseDoublePrecision)
#       error "TODO: AVX256 kernels Unimplemented for double precision"
#   endif

#define Addli__DefineMatmulKernel(name, kernel_num_rows)                       \
static inline void name(const uint32_t row,                                    \
                        const uint32_t K,                                      \
                        const uint32_t N,                                      \
                        const uint32_t col_end_16,                             \
                        const uint32_t col_end_8,                              \
                        const uint32_t remainder,                              \
                        const __m256i mask,                                    \
                        const Addli_Float *const restrict A,                   \
                        const Addli_Float *const restrict B,                   \
                        Addli_Float *const restrict C) {                       \
    uint32_t col = 0;                                                          \
    for ( ; col < col_end_16; col += 16) {                                     \
        __m256 c0[kernel_num_rows]; __m256 c1[kernel_num_rows];                \
        for (uint32_t i = 0; i < kernel_num_rows; i++) {                       \
            c0[i] = _mm256_setzero_ps();                                       \
            c1[i] = _mm256_setzero_ps();                                       \
        }                                                                      \
        for (uint32_t k = 0; k < K; k++) {                                     \
            __m256 b0 = _mm256_loadu_ps(&B[k * N + (col + 0)]);                \
            __m256 b1 = _mm256_loadu_ps(&B[k * N + (col + 8)]);                \
            for (uint32_t r = 0; r < kernel_num_rows; r++) {                   \
                __m256 a = _mm256_broadcast_ss(&A[(row + r) * K + k]);         \
                c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);                         \
                c1[r] = _mm256_fmadd_ps(a, b1, c1[r]);                         \
            }                                                                  \
        }                                                                      \
        for (uint32_t r = 0; r < kernel_num_rows; r++) {                       \
            _mm256_storeu_ps(&C[(row + r) * N + (col + 0)], c0[r]);            \
            _mm256_storeu_ps(&C[(row + r) * N + (col + 8)], c1[r]);            \
        }                                                                      \
    }                                                                          \
    for ( ; col < col_end_8; col += 8) {                                       \
        __m256 c0[kernel_num_rows];                                            \
        for (uint32_t i = 0; i < kernel_num_rows; i++) {                       \
            c0[i] = _mm256_setzero_ps();                                       \
        }                                                                      \
        for (uint32_t k = 0; k < K; k++) {                                     \
            __m256 b0 = _mm256_loadu_ps(&B[k * N + (col + 0)]);                \
            for (uint32_t r = 0; r < kernel_num_rows; r++) {                   \
                __m256 a = _mm256_broadcast_ss(&A[(row + r) * K + k]);         \
                c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);                         \
            }                                                                  \
        }                                                                      \
        for (uint32_t r = 0; r < kernel_num_rows; r++) {                       \
            _mm256_storeu_ps(&C[(row + r) * N + (col + 0)], c0[r]);            \
        }                                                                      \
    }                                                                          \
    if (remainder) {                                                           \
        __m256 c0[kernel_num_rows];                                            \
        for (uint32_t i = 0; i < kernel_num_rows; i++) {                       \
            c0[i] = _mm256_setzero_ps();                                       \
        }                                                                      \
        for (uint32_t k = 0; k < K; k++) {                                     \
            __m256 b0 = _mm256_maskload_ps(&B[k * N + col_end_8], mask);       \
            for (uint32_t r = 0; r < kernel_num_rows; r++) {                   \
                __m256 a = _mm256_broadcast_ss(&A[(row + r) * K + k]);         \
                c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);                         \
            }                                                                  \
        }                                                                      \
        for (uint32_t r = 0; r < kernel_num_rows; r++) {                       \
            _mm256_maskstore_ps(&C[(row + r) * N + col_end_8], mask, c0[r]);   \
        }                                                                      \
    }                                                                          \
}

Addli__DefineMatmulKernel(addli__matmul_block_x4, 4);
Addli__DefineMatmulKernel(addli__matmul_block_x2, 2);
Addli__DefineMatmulKernel(addli__matmul_block_x1, 1);

static inline void addli__compute_matmul(const uint16_t M,
                                         const uint16_t K,
                                         const uint16_t N,
                                         const Addli_Float *const restrict A_vals,
                                         const Addli_Float *const restrict B_vals,
                                         Addli_Float *const restrict result) {
    const uint32_t col_end_16 = (uint32_t) N & ~((uint32_t) (16 - 1));
    const uint32_t col_end_8 = (uint32_t) N & ~((uint32_t) (8 - 1));
    const uint32_t remainder = (uint32_t) N & ((uint32_t) (8 - 1));
    const __m256i mask = _mm256_loadu_si256((const __m256i*) &ADDLI__LANE_MASK_TABLE[8 - remainder]);

    uint32_t row = 0;
    for ( ; row + 4 <= M; row += 4) {
        addli__matmul_block_x4(row,
                               K,
                               N,
                               col_end_16,
                               col_end_8,
                               remainder,
                               mask,
                               A_vals,
                               B_vals,
                               result);
    }
    for ( ; row + 2 <= M; row += 2) {
        addli__matmul_block_x2(row,
                               K,
                               N,
                               col_end_16,
                               col_end_8,
                               remainder,
                               mask,
                               A_vals,
                               B_vals,
                               result);
    }
    for ( ; row < M; row ++) {
        addli__matmul_block_x1(row,
                               K,
                               N,
                               col_end_16,
                               col_end_8,
                               remainder,
                               mask,
                               A_vals,
                               B_vals,
                               result);
    }
}

#else


static inline void addli__compute_matmul(uint16_t M,
                                         uint16_t K,
                                         uint16_t N,
                                         Addli_Float const *const restrict A_vals,
                                         Addli_Float const *const restrict B_vals,
                                         Addli_Float *const restrict result) {
#define A(i, j) A_vals[(i) * K + (j)]
#define B(i, j) B_vals[(i) * N + (j)]
#define C(i, j) result[(i) * N + (j)]

    // naive
    for (uint32_t i = 0; i < M * N; i++) C(0, i) = 0.0;

    for (uint32_t row = 0; row < M; row++) {
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t col = 0; col < N; col++) {
                C(row, col) += A(row, k) * B(k, col);
            }
        }
    }

#undef A
#undef B
#undef C
}

#endif

/**
 * This computes A @ B^T
 * TODO(high-priority): OPTIMIZE
 */
static inline void addli__compute_matmul_t(uint16_t A_nrows,
                                           uint16_t A_ncols,
                                           uint16_t B_nrows,
                                           uint16_t B_ncols,
                                           Addli_Float const *const restrict A_vals,
                                           Addli_Float const *const restrict B_vals,
                                           Addli_Float *const restrict result) {
    for (uint32_t result_row = 0; result_row < A_nrows; result_row++) {
        for (uint32_t result_col = 0; result_col < B_nrows; result_col++) {
            uint32_t result_idx = result_row * B_nrows + result_col;
            result[result_idx] = 0.0;

            // result[row, col] = sum (A[row, k] * B[col, k])
            for (uint32_t k = 0; k < A_ncols; k++) {
                uint32_t A_idx = result_row * A_ncols + k;
                uint32_t B_idx = result_col * B_ncols + k;

                result[result_idx] += A_vals[A_idx] * B_vals[B_idx];
            }
        }
    }
}

/**
 * This computes A^T @ B
 * TODO(high-priority): OPTIMIZE
 */
static inline void addli__compute_t_matmul(uint16_t A_nrows,
                                           uint16_t A_ncols,
                                           uint16_t B_nrows,
                                           uint16_t B_ncols,
                                           const Addli_Float *const restrict A_vals,
                                           const Addli_Float *const restrict B_vals,
                                           Addli_Float *const restrict result) {
    for (uint64_t i = 0; i < (uint64_t) A_ncols * B_ncols; i++) result[i] = 0.0;

    for (uint32_t k = 0; k < A_nrows; k++) {
        const Addli_Float *const restrict B_row = &B_vals[k * B_ncols];

        for (uint32_t result_row = 0; result_row < A_ncols; result_row++) {
            const Addli_Float a = A_vals[k * A_ncols + result_row];
            Addli_Float *const restrict r = &result[result_row * B_ncols];

            for (uint32_t result_col = 0; result_col < B_ncols; result_col++) {
                r[result_col] += a * B_row[result_col];
            }
        }
    }
}

static void addli__advance_coordinates(int ndims,
                                       uint16_t global_coordinates[ndims],
                                       const uint16_t global_sizes[ndims],
                                       const uint32_t strides1[static restrict ndims],
                                       const uint32_t strides2[static restrict ndims],
                                       uint32_t *const linear_coordinate1,
                                       uint32_t *const linear_coordinate2) {
    for (int dim = ndims - 1; dim >= 0; dim--) {
        global_coordinates[dim]++;
        if (global_coordinates[dim] < global_sizes[dim]) {
            *linear_coordinate1 += strides1[dim];
            *linear_coordinate2 += strides2[dim];
            break;
        }

        *linear_coordinate1 -= strides1[dim] * (global_coordinates[dim] - 1);
        *linear_coordinate2 -= strides2[dim] * (global_coordinates[dim] - 1);
        global_coordinates[dim] = 0;
    }
}


// ---------- public api function implementations --------------------------------------------------

Addli_Fn Addli_Api uint32_t addli_numel(Addli_Context *ctx,
                                        Addli_Tensor_Id tid) {
    if (tid >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");
    Addli_Tensor t = ctx->graph.items[tid];
    return addli__calc_nelems(t.ndims, t.sizes);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_from_data(Addli_Context *ctx,
                                                          uint32_t n,
                                                          const Addli_Float data[n],
                                                          Addli_Tensor_Shape shape,
                                                          bool requires_grad) {
    if (shape.ndims > ADDLI_MAX_NUM_DIMS) {
        Addli__Panic("Can't exceed maximum number of dimensions allowed "
                     Addli__Str(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = Addli_Tensor_Parameter,
        .requires_grad = requires_grad,
        .ndims = shape.ndims
    };

    uint32_t nelems = addli__calc_nelems(shape.ndims, shape.sizes);

    if (nelems != n) {
        Addli__Panic("Dimension sizes must match the total number of elements.");
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (uint32_t i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }

    if (requires_grad) {
        t.grad = addli__reserve_float(&ctx->param_data, nelems);
        for (uint32_t i = 0; i < nelems; i++) {
            ctx->param_data.items[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_zeros(Addli_Context *ctx,
                                                      Addli_Tensor_Shape shape,
                                                      bool req_grad) {
    if (shape.ndims > ADDLI_MAX_NUM_DIMS) {
        Addli__Panic("Can't exceed maximum number of dimensions allowed "
                     Addli__Str(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = Addli_Tensor_Parameter,
        .requires_grad = req_grad,
        .ndims = shape.ndims
    };

    uint32_t nelems = 1;
    for (int d = 0; d < shape.ndims; d++) {
        t.sizes[d] = shape.sizes[d];
        nelems *= shape.sizes[d];
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (uint32_t i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = 0.0f;
    }

    if (req_grad) {
        t.grad = addli__reserve_float(&ctx->param_data, nelems);
        for (uint32_t i = 0; i < nelems; i++) {
            ctx->param_data.items[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_ones(Addli_Context *ctx,
                                                     Addli_Tensor_Shape shape,
                                                     bool req_grad) {
    if (shape.ndims > ADDLI_MAX_NUM_DIMS) {
        Addli__Panic("Can't exceed maximum number of dimensions allowed "
                     Addli__Str(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = Addli_Tensor_Parameter,
        .requires_grad = req_grad,
        .ndims = shape.ndims
    };

    uint32_t nelems = 1;
    for (int d = 0; d < shape.ndims; d++) {
        t.sizes[d] = shape.sizes[d];
        nelems *= shape.sizes[d];
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (uint32_t i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = 1.0f;
    }

    if (req_grad) {
        t.grad = addli__reserve_float(&ctx->param_data, nelems);
        for (uint32_t i = 0; i < nelems; i++) {
            ctx->param_data.items[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_add(Addli_Context *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b) {
    if (a >= ctx->graph.pos || b >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_add = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = Addli_Tensor_Add,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_add);

    return addli__push_tensor(&ctx->graph, t_add);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_sub(Addli_Context *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b) {
    if (a >= ctx->graph.pos || b >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_sub = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = Addli_Tensor_Sub,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_sub);

    return addli__push_tensor(&ctx->graph, t_sub);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_mul(Addli_Context *ctx,
                                                    Addli_Tensor_Id a,
                                                    Addli_Tensor_Id b) {
    if (a >= ctx->graph.pos || b >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_mul = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = Addli_Tensor_Elem_Mul,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_mul);

    return addli__push_tensor(&ctx->graph, t_mul);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_matmul(Addli_Context *ctx,
                                                       Addli_Tensor_Id a,
                                                       Addli_Tensor_Id b) {
    if (a >= ctx->graph.pos || b >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    if (t_a.ndims < 2 || t_b.ndims < 2) {
        Addli__Panic("Cannot matmul tensor with dimension less than 2 (not a matrix)");
    }

    Addli_Tensor t_matmul = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = Addli_Tensor_Mat_Mul,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broadcast_dim_sizes_mat_wise(&t_a, &t_b, &t_matmul);

    return addli__push_tensor(&ctx->graph, t_matmul);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_relu(Addli_Context *ctx, Addli_Tensor_Id a) {
    if (a >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_relu = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a },
        .type = Addli_Tensor_Relu,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    addli__copy_dim_sizes(&t_relu, &t_a);

    return addli__push_tensor(&ctx->graph, t_relu);
}

/*
 * Compute integer power of tensor items elementwise
 */
Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_pow(Addli_Context *ctx,
                                                    Addli_Tensor_Id a,
                                                    int16_t pow) {
    if (a >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_pow = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, (uint16_t) pow },
        .type = Addli_Tensor_Pow,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    addli__copy_dim_sizes(&t_pow, &t_a);

    return addli__push_tensor(&ctx->graph, t_pow);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_exp(Addli_Context *ctx,
                                                    Addli_Tensor_Id a) {
    if (a >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_exp = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a },
        .type = Addli_Tensor_Exp,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    addli__copy_dim_sizes(&t_exp, &t_a);

    return addli__push_tensor(&ctx->graph, t_exp);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_transpose(Addli_Context *ctx,
                                                          Addli_Tensor_Id a,
                                                          int dim1,
                                                          int dim2) {
    if (dim1 >= ADDLI_MAX_NUM_DIMS || dim2 >= ADDLI_MAX_NUM_DIMS) {
        Addli__Panic("Can't exceed maximum number of dimensions allowed "
                     Addli__Str(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t_a = ctx->graph.items[a];

    if (dim1 == -1) {
        dim1 = t_a.ndims - 1;
    }
    
    if (dim2 == -1) {
        dim2 = t_a.ndims - 1;
    }

    if (dim1 < 0 || dim2 < 0) {
        Addli__Panic("Can't have negative dimension index other than -1.");
    }

    Addli_Tensor t_trans = (Addli_Tensor) {
        .value = t_a.value,
        .grad = t_a.grad,
        .sizes = { 0 },
        .parents = { a, (uint16_t) ((dim2 << 8) | dim1) },
        .type = Addli_Tensor_Transpose,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    addli__copy_dim_sizes(&t_trans, &t_a);

    t_trans.sizes[dim1] = t_a.sizes[dim2];
    t_trans.sizes[dim2] = t_a.sizes[dim1];

    return addli__push_tensor(&ctx->graph, t_trans);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_reshape(Addli_Context  *ctx,
                                                        Addli_Tensor_Id a,
                                                        Addli_Tensor_Shape new_shape) {
    if (new_shape.ndims > ADDLI_MAX_NUM_DIMS) {
        Addli__Panic("Can't exceed maximum number of dimensions allowed "
                      Addli__Str(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_reshape = (Addli_Tensor) {
        .value = t_a.value,
        .grad = t_a.grad,
        .sizes = { 0 },
        .parents = { a, 0 },
        .type = Addli_Tensor_Reshape,
        .requires_grad = t_a.requires_grad,
        .ndims = new_shape.ndims
    };

    Addli__Panic("TODO this is definitely bugged so fix it");

    uint32_t nelems = 1;
    for (int d = 0; d < new_shape.ndims; d++) {
        if (new_shape.sizes[d] == -1) continue;
        nelems *= t_a.sizes[d];
    }

    int infer_dim = -1;
    uint32_t new_nelems = 1;
    for (int d = 0; d < new_shape.ndims; d++) {
        if (new_shape.sizes[d] == -1 && infer_dim == -1) {
            infer_dim = d;
            continue;
        }
        else {
            Addli__Panic("Only one dimension can be infered. Can't pass multiple -1 for reshape.");
        }
        t_reshape.sizes[d] = new_shape.sizes[d];
        new_nelems *= new_shape.sizes[d];
    }

    if (infer_dim != -1) {
        t_reshape.sizes[infer_dim] = nelems / new_nelems;
        new_nelems *= t_reshape.sizes[infer_dim];
    }

    if (new_nelems != nelems) {
        Addli__Panic("New dimension sizes must match number of existing elements.");
    }

    return addli__push_tensor(&ctx->graph, t_reshape);
}

Addli_Fn Addli_Api Addli_Tensor_Id addli_tensor_sum(Addli_Context *ctx,
                                                    Addli_Tensor_Id a,
                                                    int ndims,
                                                    const int dims[ndims],
                                                    bool keep_dims) {
    Addli_Tensor t_a = ctx->graph.items[a];

    if (ndims > t_a.ndims) {
        Addli__Panic("Cannot sum over more dimensions than a tensor has.");
    }

    Addli_Tensor t_sum = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, 0 },
        .type = Addli_Tensor_Sum,
        .requires_grad = t_a.requires_grad,
        .ndims = 0
    };

    uint16_t mask = 0;

    // If user passes in shorthand for summing all dimensions
    if (ndims <= 0) {
        mask = (1U << t_a.ndims) - 1;
        t_sum.parents[1] = mask;

        if (keep_dims) {
            t_sum.ndims = t_a.ndims;
            for (int d = 0; d < t_sum.ndims; d++) t_sum.sizes[d] = 1;
        }

        return addli__push_tensor(&ctx->graph, t_sum);
    }

    for (int d = 0; d < ndims; d++) {
        if (dims[d] == -1) {
            mask |=  1U << (t_a.ndims - 1);
        }
        else {
            mask |= 1U << dims[d];
        }
    }

    t_sum.parents[1] = mask;

    if (keep_dims) {
        t_sum.ndims = t_a.ndims;
    }
    else {
        t_sum.ndims = t_a.ndims - Addli_PopCount(mask);
    }

    int sum_dim = 0;
    for (int d = 0; d < t_a.ndims; d++) {
        if ((mask & (1U << d))) {
            if (keep_dims) t_sum.sizes[sum_dim++] = 1;
            continue;
        }
        else {
            t_sum.sizes[sum_dim++] = t_a.sizes[d];
        }
    }

    return addli__push_tensor(&ctx->graph, t_sum);
}

Addli_Fn Addli_Api void addli_set_param_value(Addli_Context *ctx,
                                              Addli_Tensor_Id t_id,
                                              const Addli_Float *data) {
    if (t_id >= ctx->graph.pos) Addli__Panic("Out of bounds index for set param.");

    Addli_Tensor t = ctx->graph.items[t_id];

    if (t.type != Addli_Tensor_Parameter) {
        Addli__Panic("Cannot set non parameter type tensor's data.");
    }

    uint32_t nelems = addli__calc_nelems(t.ndims, t.sizes);

    for (uint32_t i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }
}

void addli_tensor_compute(Addli_Context *ctx,
                          Addli_Tensor_Id t_id) {
    Addli__Check(
        if (t_id >= ctx->graph.pos) Addli__Panic("Tensor index out of bounds.");
    );

    if (!ctx->topo_ordering) {
        ctx->topo_ordering = (Addli_Tensor_Id*) Addli_Calloc(ctx->graph.pos,
                                                             sizeof(Addli_Tensor_Id));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }
    else if (ctx->tensor_to_compute != t_id) {
        ctx->topo_ordering =
            (Addli_Tensor_Id*) Addli_Realloc(ctx->topo_ordering,
                                             ctx->graph.pos * sizeof(Addli_Tensor_Id));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }

    ctx->op_data.pos = 0;

    for (uint16_t i = 0; i < ctx->nordered; i++) {
        Addli_Tensor_Id idx = ctx->topo_ordering[i];

        if (ctx->graph.items[idx].type == Addli_Tensor_Parameter) continue;

        if (ctx->graph.items[idx].type == Addli_Tensor_Transpose ||
            ctx->graph.items[idx].type == Addli_Tensor_Reshape) {
            Addli_Tensor_Id parent1_id = ctx->graph.items[idx].parents[0];

            ctx->graph.items[idx].value = ctx->graph.items[parent1_id].value;
            ctx->graph.items[idx].grad = ctx->graph.items[parent1_id].grad;

            continue;
        }

        uint32_t nelems = addli__calc_nelems(ctx->graph.items[idx].ndims,
                                             ctx->graph.items[idx].sizes);

        ctx->graph.items[idx].value = addli__reserve_float(&ctx->op_data, nelems);

        if (ctx->graph.items[idx].requires_grad) {
            ctx->graph.items[idx].grad = addli__reserve_float(&ctx->op_data, nelems);
            for (uint32_t temp = 0; temp < nelems; temp++) {
                ctx->op_data.items[ctx->graph.items[idx].grad + temp] = 0.0f;
            }
        }

        Addli_Tensor t_curr = ctx->graph.items[idx];
        Addli_Float *t_curr_values = &ctx->op_data.items[t_curr.value];

        switch(t_curr.type) {
            case Addli_Tensor_Parameter:
            case Addli_Tensor_Transpose:
            case Addli_Tensor_Reshape: {
            } break;

            case Addli_Tensor_Sum:
            case Addli_Tensor_Relu:
            case Addli_Tensor_Pow:
            case Addli_Tensor_Exp: {
                Addli_Tensor t_parent = ctx->graph.items[t_curr.parents[0]];

                Addli_Float *parent_values = t_parent.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent.value] :
                                             &ctx->op_data.items[t_parent.value];

                if (t_curr.type == Addli_Tensor_Sum) {
                    uint32_t parent_nelems = addli__calc_nelems(t_parent.ndims, t_parent.sizes);

                    for (uint32_t i = 0; i < nelems; i++) {
                        t_curr_values[i] = (Addli_Float) 0;
                    }

                    // check special case where we are summing everything into
                    // a scalar
                    if (t_curr.ndims == 0) {
                        for (uint32_t i = 0; i < parent_nelems; i++) {
                            t_curr_values[0] += parent_values[i];
                        }
                        break;
                    }

                    uint16_t mask = t_curr.parents[1];

                    uint32_t parent_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                    addli__calc_strides(t_parent.ndims,
                                        t_parent.sizes,
                                        t_parent.ndims,
                                        parent_strides);

                    uint32_t t_curr_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                    uint32_t stride = 1;
                    for (int d = t_parent.ndims - 1; d >= 0; d--) {
                        if (mask & (1U << d)) {
                            t_curr_strides[d] = 0;
                        }
                        else {
                            t_curr_strides[d] = stride;
                            stride *= t_parent.sizes[d];
                        }
                    }

                    uint32_t global_coordinates[ADDLI_MAX_NUM_DIMS] = { 0 };
                    uint32_t parent_linear_coord = 0;
                    uint32_t t_curr_linear_coord = 0;

                    for (uint32_t i = 0; i < parent_nelems; i++) {
                        t_curr_values[t_curr_linear_coord] += parent_values[parent_linear_coord];

                        for (int d = 0; d < t_parent.ndims; d++) {
                            global_coordinates[d]++;
                            if (global_coordinates[d] < t_parent.sizes[d]) {
                                parent_linear_coord += parent_strides[d];
                                t_curr_linear_coord += t_curr_strides[d];
                                break;
                            }

                            parent_linear_coord -= (global_coordinates[d] - 1) * parent_strides[d];
                            t_curr_linear_coord -= (global_coordinates[d] - 1) * t_curr_strides[d];
                            global_coordinates[d] = 0;
                        }
                    }
                }
                else if (t_curr.type == Addli_Tensor_Relu) {
                    addli__compute_relu_on_slice(nelems,
                                                 parent_values,
                                                 t_curr_values);
                }
                else if (t_curr.type == Addli_Tensor_Exp) {
                    addli__compute_exp_on_slice(nelems,
                                                parent_values,
                                                t_curr_values);
                }
                else if (t_curr.type == Addli_Tensor_Pow) {
                    int16_t exponent = (int16_t) ctx->graph.items[idx].parents[1];
                    addli__compute_pow_on_slice(nelems,
                                                parent_values,
                                                exponent,
                                                t_curr_values);
                }
            } break;

           case Addli_Tensor_Add:
           case Addli_Tensor_Sub:
           case Addli_Tensor_Elem_Mul: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                Addli_Float *parent1_values = t_parent1.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent2.value] :
                                              &ctx->op_data.items[t_parent2.value];

                uint16_t global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t p1_linear_coord = 0;
                uint32_t p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);

                for (uint32_t elem_idx = 0; elem_idx < nelems; elem_idx++) {
                    if (t_curr.type == Addli_Tensor_Add) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] +
                                                  parent2_values[p2_linear_coord];
                    }
                    else if (t_curr.type == Addli_Tensor_Sub) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] -
                                                  parent2_values[p2_linear_coord];
                    }
                    else if (t_curr.type == Addli_Tensor_Elem_Mul) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] *
                                                  parent2_values[p2_linear_coord];
                    }

                    addli__advance_coordinates(t_curr.ndims,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
                }
            } break; 

            case Addli_Tensor_Mat_Mul: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                Addli_Float *parent1_values = t_parent1.type == Addli_Tensor_Parameter ?
                                            &ctx->param_data.items[t_parent1.value] :
                                            &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == Addli_Tensor_Parameter ?
                                            &ctx->param_data.items[t_parent2.value] :
                                            &ctx->op_data.items[t_parent2.value];



                uint32_t num_batches = 1;
                for (int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                uint32_t result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                              t_curr.sizes[t_curr.ndims - 1];

                uint16_t global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t p1_linear_coord = 0;
                uint32_t p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);

                for (uint32_t batch = 0; batch < num_batches; batch++) {
                    addli__compute_matmul(t_parent1.sizes[t_parent1.ndims - 2],
                                          t_parent1.sizes[t_parent1.ndims - 1],
                                          t_parent2.sizes[t_parent2.ndims - 1],
                                          &parent1_values[p1_linear_coord],
                                          &parent2_values[p2_linear_coord],
                                          &t_curr_values[batch * result_mat_size]);

                    addli__advance_coordinates(t_curr.ndims - 2,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
                }

            } break;

            default:
                Addli__Panic("Unknown / unimplemented tensor type.");
                break;
        }
    }
}

void addli_backward(Addli_Context *ctx) {
    Addli__Check(
        if (ctx->nordered == 0 || !ctx->topo_ordering)
            Addli__Panic("Need addli_tensor_compute on a tensor before calling addli_backward.");
    );

    Addli_Tensor t_last = ctx->graph.items[ctx->topo_ordering[ctx->nordered - 1]];

    Addli__Check(
        if (!t_last.requires_grad)
            Addli__Panic("Cannot call backward for a tensor that doesn't require gradients.");
        if (t_last.type == Addli_Tensor_Parameter)
            Addli__Panic("Cannot do backward pass for parameter tensors.");
    );

    if (t_last.ndims == 0 && ctx->op_data.items[t_last.grad] == (Addli_Float) 0) {
        ctx->op_data.items[t_last.grad] = (Addli_Float) 1.0;
    }

    for (uint16_t i = ctx->nordered; i > 0; i--) {
        Addli_Tensor_Id t_id = ctx->topo_ordering[i - 1];
        Addli_Tensor t_curr = ctx->graph.items[t_id];

        if (!t_curr.requires_grad) continue;

        Addli_Float *t_curr_values = &ctx->op_data.items[t_curr.value];
        Addli_Float *t_curr_grad = &ctx->op_data.items[t_curr.grad];

        uint32_t nelems = addli__calc_nelems(t_curr.ndims, t_curr.sizes);

        switch(t_curr.type) {
            case Addli_Tensor_Parameter:
            case Addli_Tensor_Reshape:
            case Addli_Tensor_Transpose: break;

            case Addli_Tensor_Sum:
            case Addli_Tensor_Relu:
            case Addli_Tensor_Pow:
            case Addli_Tensor_Exp: {
                Addli_Tensor t_parent = ctx->graph.items[t_curr.parents[0]];

                Addli_Float *parent_values = t_parent.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent.value] :
                                             &ctx->op_data.items[t_parent.value];

                Addli_Float *parent_grads = t_parent.type == Addli_Tensor_Parameter ?
                                            &ctx->param_data.items[t_parent.grad] :
                                            &ctx->op_data.items[t_parent.grad];

                // TODO: think about where we want to move this to its own inlined function or not
                if (t_curr.type == Addli_Tensor_Sum) {
                    uint32_t parent_nelems = 1;
                    for (int d = 0; d < t_parent.ndims; d++) {
                        parent_nelems *= t_parent.sizes[d];
                    }

                    uint16_t mask = t_curr.parents[1];

                    uint32_t parent_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                    addli__calc_strides(t_parent.ndims,
                                        t_parent.sizes,
                                        t_parent.ndims,
                                        parent_strides);

                    uint32_t t_curr_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                    uint32_t stride = 1;
                    for (int d = t_parent.ndims - 1; d >= 0; d--) {
                        if (mask & (1U << d)) {
                            t_curr_strides[d] = 0;
                        }
                        else {
                            t_curr_strides[d] = stride;
                            stride *= t_parent.sizes[d];
                        }
                    }

                    uint32_t global_coordinates[ADDLI_MAX_NUM_DIMS] = { 0 };
                    uint32_t parent_linear_coord = 0;
                    uint32_t t_curr_linear_coord = 0;

                    for (uint32_t i = 0; i < parent_nelems; i++) {
                        parent_grads[parent_linear_coord] += t_curr_grad[t_curr_linear_coord];

                        for (int d = 0; d < t_parent.ndims; d++) {
                            global_coordinates[d]++;
                            if (global_coordinates[d] < t_parent.sizes[d]) {
                                parent_linear_coord += parent_strides[d];
                                t_curr_linear_coord += t_curr_strides[d];
                                break;
                            }

                            parent_linear_coord -= (global_coordinates[d] - 1) * parent_strides[d];
                            t_curr_linear_coord -= (global_coordinates[d] - 1) * t_curr_strides[d];
                            global_coordinates[d] = 0;
                        }
                    }
                }
                else if (t_curr.type == Addli_Tensor_Relu) {
                    addli__backward_relu_on_slice(nelems,
                                                  t_curr_grad,
                                                  parent_values,
                                                  parent_grads);
                }
                else if (t_curr.type == Addli_Tensor_Exp) {
                    addli__backward_exp_on_slice(nelems,
                                                 t_curr_grad,
                                                 t_curr_values,
                                                 parent_grads);
                }
                else if (t_curr.type == Addli_Tensor_Pow) {
                    int16_t exponent = (int16_t) ctx->graph.items[t_id].parents[1];
                    addli__backward_pow_on_slice(nelems,
                                                 t_curr_grad,
                                                 parent_values,
                                                 exponent,
                                                 parent_grads);
                }
            } break;

           case Addli_Tensor_Add:
           case Addli_Tensor_Sub:
           case Addli_Tensor_Elem_Mul: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                if (!t_parent1.requires_grad && !t_parent2.requires_grad) break;

                Addli_Float *parent1_values = t_parent1.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent2.value] :
                                              &ctx->op_data.items[t_parent2.value];

                Addli_Float *parent1_grads = t_parent1.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent1.grad] :
                                             &ctx->op_data.items[t_parent1.grad];

                Addli_Float *parent2_grads = t_parent2.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent2.grad] :
                                             &ctx->op_data.items[t_parent2.grad];

                uint16_t global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                uint32_t parent2_strides[ADDLI_MAX_NUM_DIMS] = {0};
                uint32_t p1_linear_coord = 0;
                uint32_t p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);


                for (uint32_t elem_idx = 0; elem_idx < nelems; elem_idx++) {
                    if (t_curr.type == Addli_Tensor_Add) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] += t_curr_grad[elem_idx];
                        }
                    }
                    else if (t_curr.type == Addli_Tensor_Sub) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] -= t_curr_grad[elem_idx];
                        }
                    }
                    else if (t_curr.type == Addli_Tensor_Elem_Mul) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx] *
                                                              parent2_values[p2_linear_coord];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] += t_curr_grad[elem_idx] *
                                                              parent1_values[p1_linear_coord];
                        }
                    }

                    addli__advance_coordinates(t_curr.ndims,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
                }
            } break; 

            case Addli_Tensor_Mat_Mul: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                if (!t_parent1.requires_grad && !t_parent2.requires_grad) break;

                uint32_t num_batches = 1;
                for (int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                uint32_t result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                           t_curr.sizes[t_curr.ndims - 1];

                uint32_t p1_mat_size = t_parent1.sizes[t_parent1.ndims - 2] *
                                       t_parent1.sizes[t_parent1.ndims - 1];

                uint32_t p2_mat_size = t_parent2.sizes[t_parent2.ndims - 2] *
                                       t_parent2.sizes[t_parent2.ndims - 1];

                uint32_t scratch_idx = addli__reserve_float(
                    &ctx->op_data,
                    Addli_Max(p1_mat_size, p2_mat_size)
                );

                Addli_Float *scratch_buff = &ctx->op_data.items[scratch_idx];

                Addli_Float *parent1_values = t_parent1.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == Addli_Tensor_Parameter ?
                                              &ctx->param_data.items[t_parent2.value] :
                                              &ctx->op_data.items[t_parent2.value];

                Addli_Float *parent1_grads = t_parent1.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent1.grad] :
                                             &ctx->op_data.items[t_parent1.grad];

                Addli_Float *parent2_grads = t_parent2.type == Addli_Tensor_Parameter ?
                                             &ctx->param_data.items[t_parent2.grad] :
                                             &ctx->op_data.items[t_parent2.grad];

                // reassign pointers to the values and grads for current node
                // since `addli__reserve_float` might have caused a realloc
                t_curr_values = &ctx->op_data.items[t_curr.value];
                t_curr_grad = &ctx->op_data.items[t_curr.grad];

                uint16_t global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                uint32_t p1_linear_coord = 0;
                uint32_t p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);

                for (uint64_t batch = 0; batch < num_batches; batch++) {
                    if (t_parent1.requires_grad) {
                        addli__compute_matmul_t(t_curr.sizes[t_curr.ndims - 2],
                                                t_curr.sizes[t_curr.ndims - 1],
                                                t_parent2.sizes[t_parent2.ndims - 2],
                                                t_parent2.sizes[t_parent2.ndims - 1],
                                                &t_curr_grad[batch * result_mat_size],
                                                &parent2_values[p2_linear_coord],
                                                scratch_buff);

                        for (uint32_t temp = 0; temp < p1_mat_size; temp++) {
                            parent1_grads[p1_linear_coord + temp] += scratch_buff[temp];
                        }

                        ctx->op_data.pos = scratch_idx;
                    }

                    if (t_parent2.requires_grad) {
                        addli__compute_t_matmul(t_parent1.sizes[t_parent1.ndims - 2],
                                                t_parent1.sizes[t_parent1.ndims - 1],
                                                t_curr.sizes[t_curr.ndims - 2],
                                                t_curr.sizes[t_curr.ndims - 1],
                                                &parent1_values[p1_linear_coord],
                                                &t_curr_grad[batch * result_mat_size],
                                                scratch_buff);

                        for (uint32_t temp = 0; temp < p2_mat_size; temp++) {
                            parent2_grads[p2_linear_coord + temp] += scratch_buff[temp];
                        }
                    }

                    addli__advance_coordinates(t_curr.ndims - 2,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
                }

                ctx->op_data.pos = scratch_idx;
            } break;

            default:
                Addli__Panic("Unknown / unimplemented tensor type.");
                break;
        }
    }
}

void addli_print_graphviz(FILE* file, Addli_Context ctx) {
    Addli__Panic("todo");
}

#endif
