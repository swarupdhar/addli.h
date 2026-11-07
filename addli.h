#ifndef ADDLI_H
#define ADDLI_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#define ADDLI_XSTR(a) #a
#define ADDLI_STR(a) ADDLI_XSTR(a)

#define ADDLI_PANIC(str)                                                       \
    do {                                                                       \
        fprintf(stderr,                                                        \
                "[PANIC] "                                                     \
                ADDLI_STR(__FILE__) ":" ADDLI_STR(__LINE__) " "                \
                str "\n");                                                     \
        exit(-1);                                                              \
    } while (0)

#define ADDLI_MAX(a, b) ((a) > (b) ? a : b)
#define ADDLI_MIN(a, b) ((a) < (b) ? a : b)

#ifndef ADDLI_CALLOC
#   define ADDLI_CALLOC calloc
#endif

#ifndef ADDLI_REALLOC
#   define ADDLI_REALLOC realloc
#endif

#ifndef ADDLI_FREE
#   define ADDLI_FREE free
#endif

#ifdef ADDLI_ENABLE_CHECKS
#   define ADDLI_CHECK(...) __VA_ARGS__
#else
#   define ADDLI_CHECK(...)
#endif

#define ADDLI_TENSOR_TYPE_LIST(X)                                              \
    X(ADDLI_TENSOR_PARAMETER)                                                  \
    X(ADDLI_TENSOR__UNARY_OP_START)                                            \
    X(ADDLI_TENSOR_RELU)                                                       \
    X(ADDLI_TENSOR_POW)                                                        \
    X(ADDLI_TENSOR_EXP)                                                        \
    X(ADDLI_TENSOR__BINARY_OP_START)                                           \
    X(ADDLI_TENSOR_ADD)                                                        \
    X(ADDLI_TENSOR_SUB)                                                        \
    X(ADDLI_TENSOR_ELEM_MUL)                                                   \
    X(ADDLI_TENSOR_MAT_MUL)                                                    

#define ADDLI_TENSOR_HAS_SECOND_PARENT(type) (type) > ADDLI_TENSOR__BINARY_OP_START

#define X(op) op,
typedef enum {
    ADDLI_TENSOR_TYPE_LIST(X)
} __attribute__((packed)) Addli_Tensor_Type; // TODO: make this work on msvc
#undef X

#define X(op) ADDLI_STR(op),
static const char *ADDLI_TENSOR_TYPE_AS_STR[] = {
    ADDLI_TENSOR_TYPE_LIST(X)
};
#undef X

typedef uint32_t        Addli_Offset;
typedef Addli_Offset    Addli_USize;
typedef uint16_t        Addli_Dim_Size;
typedef uint16_t        Addli_TID;
typedef Addli_TID       Addli_TID_UInt;
typedef int8_t          Addli_ND_Int;

#ifndef ADDLI_MAX_NUM_DIMS
#   define ADDLI_MAX_NUM_DIMS 8
#endif

// TODO: think about packing the Addli_Tensor_Type enum. Currently it is 4
//       bytes but we can get away with 2 which would make our struct a nice 32
//       bytes. So, on a 64 byte cache line we will get 2 full ones
// TODO: think about whether we should allow for different dtypes (float, int,
//       small float format, etc ...) and use a general arena to store all data
typedef struct {
    Addli_Offset        value;
    Addli_Offset        grad;
    Addli_Dim_Size      sizes[ADDLI_MAX_NUM_DIMS];
    Addli_TID           parents[2];
    Addli_Tensor_Type   type;
    bool                requires_grad;
    Addli_ND_Int        ndims;
} Addli_Tensor;

#ifndef ADDLI_TENSOR_ARRAY_INIT_CAP
#   define ADDLI_TENSOR_ARRAY_INIT_CAP 64
#endif

typedef struct {
    Addli_Tensor    *items;
    Addli_TID_UInt  capacity;
    Addli_TID_UInt  pos;
} Addli_Tensor_Array;

#ifndef ADDLI_FLOAT_TYPE
#   define ADDLI_FLOAT_TYPE float
#endif

typedef ADDLI_FLOAT_TYPE Addli_Float;

#ifndef ADDLI_FLOAT_ARRAY_INIT_CAP
#   define ADDLI_FLOAT_ARRAY_INIT_CAP 128
#endif

// TODO: start of items should probably be aligned to 16 for SIMD and maybe
//       even consider aligning to 64 for cache for later threading
typedef struct {
    Addli_Float     *items;
    Addli_USize     capacity;
    Addli_Offset    pos;
} Addli_Float_Array;

typedef struct {
    Addli_Tensor_Array  graph;
    Addli_Float_Array   param_data;
    Addli_Float_Array   op_data;
    Addli_TID           tensor_to_compute;
    Addli_TID           *topo_ordering;
    Addli_TID_UInt      nordered;
} Addli_Context;

// TODO: maybe consider writing custom wrapper allocation function around
//       malloc / calloc to ensure cache alignment of our data so that if we
//       decide to pursue multithreading we can avoid false sharing. This also
//       allows us to have support for custom alignment requirements


Addli_TID addli__push_tensor(Addli_Tensor_Array *arr,
                                   Addli_Tensor       t);

Addli_Offset addli__reserve_float(Addli_Float_Array *arr,
                                  Addli_USize       n);

Addli_TID_UInt addli__topo_sort(Addli_Tensor_Array *arr,
                                Addli_TID          start,
                                Addli_TID          result[arr->pos]);

Addli_TID addli_tensor_zeros(Addli_Context  *ctx,
                             Addli_ND_Int   ndims,
                             Addli_Dim_Size sizes[ndims],
                             bool           req_grad);

Addli_TID addli_tensor_ones(Addli_Context  *ctx,
                            Addli_ND_Int   ndims,
                            Addli_Dim_Size sizes[ndims],
                            bool           req_grad);

Addli_TID addli_tensor_add(Addli_Context *ctx,
                           Addli_TID     a,
                           Addli_TID     b);

Addli_TID addli_tensor_sub(Addli_Context *ctx,
                           Addli_TID     a,
                           Addli_TID     b);

Addli_TID addli_tensor_mul(Addli_Context *ctx,
                           Addli_TID     a,
                           Addli_TID     b);

Addli_TID addli_tensor_mat_mul(Addli_Context *ctx,
                               Addli_TID     a,
                               Addli_TID     b);

Addli_TID addli_tensor_relu(Addli_Context *ctx,
                            Addli_TID     a);

Addli_TID addli_tensor_pow(Addli_Context *ctx,
                           Addli_TID     a,
                           int16_t       pow);

Addli_TID addli_tensor_exp(Addli_Context *ctx,
                           Addli_TID     a);

// TODO: finish matmul, matmul_t, t_matmal
// TODO: implement addli_tensor and addli_tensor_from_data
// TODO: implement softmax, sigmoid, sum, transpose, reshape operations
// TODO: implement nn model api
// TODO: implement optimizer
// TODO: implement data loaders?

void addli_set_param_value(Addli_Context *ctx,
                           Addli_TID     t_id,
                           Addli_Float   *data);

void addli_tensor_compute(Addli_Context *ctx,
                          Addli_TID     t_id);

void addli_backward(Addli_Context *ctx);

void addli_print_graphviz(FILE* file, Addli_Context ctx);

#endif


#ifdef ADDLI_IMPLEMENTATION

Addli_TID addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor t) {
    if (!arr->items) {
        arr->capacity = ADDLI_TENSOR_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Tensor*) ADDLI_CALLOC(arr->capacity, sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for tensor array.");
    }

    ADDLI_CHECK(
        if (arr->pos == UINT16_MAX) {
            ADDLI_PANIC("Reached maximum number of tensors.");
        }
    );

    if (arr->pos >= arr->capacity) {
        ADDLI_CHECK(
            if (arr->capacity & 0x8000 != 0) arr->capacity = UINT16_MAX / 2;
        );
        arr->capacity *= 2;
        arr->items = (Addli_Tensor*) ADDLI_REALLOC(arr->items,
                                                   arr->capacity * sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for tensor array.");
    }

    Addli_TID_UInt pos = arr->pos++;
    arr->items[pos] = t;
    return pos;
}

// TODO: figure out how to make sure each block is stack and cache aligned
Addli_Offset addli__reserve_float(Addli_Float_Array *arr,
                                  Addli_USize n) {
    if (!arr->items) {
        arr->capacity = ADDLI_FLOAT_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Float*) ADDLI_CALLOC(arr->capacity, sizeof(Addli_Float));
        if (!arr->items) ADDLI_PANIC("Could not allocate memory for float array.");
    }

    ADDLI_CHECK(
        if (arr->pos == UINT32_MAX || (uint64_t) arr->pos + (uint64_t) n > (uint64_t) UINT32_MAX)
            ADDLI_PANIC("Reached maximum number of float elements.");
    );

    if ((uint64_t) arr->pos + (uint64_t) n >= (uint64_t) arr->capacity) {
        ADDLI_CHECK(
            if (arr->capacity & 0x80000000 != 0) arr->capacity = UINT32_MAX / 2;
        );
        arr->capacity *= 2;
        arr->items = (Addli_Float*) ADDLI_REALLOC(arr->items,
                                                  arr->capacity * sizeof(Addli_Float));
        if (!arr->items) ADDLI_PANIC("Could not allocate memory for float array.");
    }

    Addli_Offset pos = arr->pos;
    arr->pos += n;
    return pos;
}

Addli_TID_UInt addli__topo_sort(Addli_Tensor_Array *arr,
                                Addli_TID t_id,
                                Addli_TID result[arr->pos]) {
    ADDLI_CHECK(
        if (t_id >= arr->pos) ADDLI_PANIC("Index out of bounds for topo_sort.");
    );

    bool *visited = (bool*) ADDLI_CALLOC(arr->pos, sizeof(bool));
    if (!visited) ADDLI_PANIC("Couldn't allocate memory :(");
    for (Addli_TID_UInt i = 0; i < arr->pos; i++) {
        visited[i] = false;
    }

    Addli_TID_UInt stack_count = 0;
    Addli_TID_UInt result_idx = 0;

    stack_count++;
    result[arr->pos - stack_count] = t_id;
    while (stack_count) {
        t_id = result[arr->pos - stack_count];

        if (visited[index]) {
            result[result_idx++] = t_id;
            stack_count--;
            continue;
        }
        visited[t_id] = true;

        if (arr->items[t_id].type == ADDLI_TENSOR_PARAMETER) {
            result[result_idx++] = t_id;
            stack_count--;
            continue;
        }

        if (!visited[arr->items[t_id].parents[0]]) {
            stack_count++;
            result[arr->pos - stack_count] = arr->items[t_id].parents[0];
        }

        if (ADDLI_TENSOR_HAS_SECOND_PARENT(arr->items[t_id].type)) {
            if (!visited[arr->items[t_id].parents[1]]) {
                stack_count++;
                result[arr->pos - stack_count] = arr->items[t_id].parents[1];
            }
        }
    }

    ADDLI_FREE(visited);
    return result_idx;
}

Addli_TID addli_tensor_zeros(Addli_Context *ctx,
                             Addli_ND_Int ndims,
                             Addli_Dim_Size sizes[ndims],
                             bool req_grad) {
    ADDLI_CHECK(
        if (ndims > ADDLI_MAX_NUM_DIMS)
            ADDLI_PANIC("Can't exceed maximum number of dimensions allowed "
                        ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    );

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = ADDLI_TENSOR_PARAMETER,
        .requires_grad = req_grad,
        .ndims = ndims
    };

    Addli_USize nelems = 1;
    for (Addli_ND_Int d = 0; d < ndims; d++) {
        t.sizes[d] = sizes[d];
        nelems *= sizes[d];
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (Addli_Offset i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = 0.0f;
    }

    if (req_grad) {
        t.grad = addli__reserve_float(&ctx->param_data, nelems);
        for (Addli_Offset i = 0; i < nelems; i++) {
            ctx->param_data[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_TID addli_tensor_ones(Addli_Context *ctx,
                            Addli_ND_Int ndims,
                            Addli_Dim_Size sizes[ndims],
                            bool req_grad) {
    ADDLI_CHECK(
        if (ndims > ADDLI_MAX_NUM_DIMS)
            ADDLI_PANIC("Can't exceed maximum number of dimensions allowed "
                        ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    );

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = ADDLI_TENSOR_PARAMETER,
        .requires_grad = req_grad,
        .ndims = ndims
    };

    Addli_USize nelems = 1;
    for (Addli_NDim_Int d = 0; d < ndims; d++) {
        t.sizes[d] = sizes[d];
        nelems *= sizes[d];
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (Addli_Offset i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = 1.0f;
    }

    if (req_grad) {
        t.grad = addli__reserve_float(&ctx->param_data, nelems);
        for (Addli_Offset i = 0; i < nelems; i++) {
            ctx->param_data[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

// TODO: check if we can redo the logic now that we allow for negative numbers
//       for dimension
static void addli__broacast_dim_sizes_elem_wise(Addli_Tensor const *const restrict t_a,
                                                Addli_Tensor const *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    Addli_NDim_Int d_a = t_a->ndims;
    Addli_NDim_Int d_b = t_b->ndims;
    Addli_NDim_Int d_r = ADDLI_MAX(d_a, d_b);
    result->ndims = d_r;

    while (d_a && d_b) {
        if (t_a->sizes[d_a - 1] != t_b->sizes[d_b - 1] &&
            t_a->sizes[d_a - 1] != 1 &&
            t_b->sizes[d_b - 1] != 1) {
            ADDLI_PANIC("Incompatible dimension sizes.");
        }
        result->sizes[d_r - 1] = ADDLI_MAX(t_a->sizes[d_a - 1], t_b->sizes[d_b - 1]);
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

Addli_TID addli_tensor_add(Addli_Context *ctx,
                           Addli_TID a,
                           Addli_TID b) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos || b >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_add = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_ADD,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_add);

    return addli__push_tensor(&ctx->graph, t_add);
}

Addli_TID addli_tensor_sub(Addli_Context *ctx,
                           Addli_TID a,
                           Addli_TID b) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos || b >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_sub = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_SUB,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_sub);

    return addli__push_tensor(&ctx->graph, t_sub);
}

Addli_TID addli_tensor_mul(Addli_Context *ctx,
                           Addli_TID a,
                           Addli_TID b) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos || b >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    Addli_Tensor t_mul = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_ELEM_MUL,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broacast_dim_sizes_elem_wise(&t_a, &t_b, &t_mul);

    return addli__push_tensor(&ctx->graph, t_mul);
}

static void addli__broadcast_dim_sizes_mat_wise(const Addli_Tensor *const restrict t_a,
                                                const Addli_Tensor *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    Addli_ND_Int d_a = t_a->ndims;
    Addli_ND_Int d_b = t_b->ndims;
    Addli_ND_Int d_r = ADDLI_MAX(d_a, d_b); 
    result->ndims = d_r;

    ADDLI_CHECK(
        if (t_a->sizes[d_a - 1] != t_b->sizes[t_b - 2]) ADDLI_PANIC("Incompatible matrix sizes");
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
            ADDLI_PANIC("Incompatible dimension sizes.");
        }
        result->sizes[d_r - 1] = ADDLI_MAX(t_a->sizes[d_a - 1], t_b->sizes[d_b - 1]);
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

Addli_TID addli_tensor_mat_mul(Addli_Context *ctx,
                               Addli_TID a,
                               Addli_TID b) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos || b >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];
    Addli_Tensor t_b = ctx->graph.items[b];

    ADDLI_CHECK(
        if (t_a.ndims < 2 || t_b.ndims < 2)
            ADDLI_PANIC("Cannot matmul tensor with dimension less than 2 (not a matrix)");
    );

    Addli_Tensor t_matmul = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_MAT_MUL,
        .requires_grad = t_a.requires_grad || t_b.requires_grad,
        .ndims = 0,
    };

    addli__broadcast_dim_sizes_mat_wise(&t_a, &t_b, &t_matmul);

    return addli__push_tensor(&ctx->graph, t_matmul);
}

Addli_TID addli_tensor_relu(Addli_Context *ctx,
                            Addli_TID a) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_relu = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a },
        .type = ADDLI_TENSOR_RELU,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    for (Addli_NDims d = 0; d < t_a.ndims; d++) {
        t_relu.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_relu);
}

Addli_TID addli_tensor_pow(Addli_Context *ctx,
                           Addli_TID a,
                           int16_t pow) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_pow = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, (Addli_TID) pow },
        .type = ADDLI_TENSOR_POW,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    for (Addli_NDims d = 0; d < t_a.ndims; d++) {
        t_pow.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_pow);
}

Addli_TID addli_tensor_exp(Addli_Context *ctx,
                           Addli_TID a) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_exp = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a },
        .type = ADDLI_TENSOR_EXP,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    for (Addli_NDims d = 0; d < t_a.ndims; d++) {
        t_exp.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_exp);
}

void addli_set_param_value(Addli_Context *ctx,
                           Addli_TID t_id,
                           Addli_Float *data) {
    ADDLI_CHECK(
        if (t_id >= ctx->graph.pos) ADDLI_PANIC("Out of bounds index for set param.");
    );

    Addli_Tensor t = ctx->graph.items[t_id];

    ADDLI_CHECK(
        if (t.type != ADDLI_TENSOR_PARAMETER)
            ADDLI_PANIC("Cannot set non parameter type tensor's data.");
    );

    Addli_USize nelems = 1;
    for (Addli_NDim d = 0; d < t.ndims; d++) {
        nelems *= t.sizes[d];
    }

    for (Addli_Offset i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }
}

static inline void addli__compute_relu_on_slice(Addli_USize ndata,
                                                Addli_Float const *const restrict values[ndata],
                                                Addli_Float *const restrict result[ndata]) {
    for (Addli_Offset i = 0; i < ndata; i++) {
        result[i] = ADDLI_MAX(0, values[i]);
    }
}

static inline void addli__backward_relu_on_slice(Addli_USize ndata,
                                                 Addli_Float const *const restrict in_grads[ndata],
                                                 Addli_Float const *const restrict values[ndata],
                                                 Addli_Float *const restrict result[ndata]) {
    for (Addli_Offset i = 0; i < ndata; i++) {
        result[i] += values[i] > 0 ?
                     in_grads[i] :
                     0;
    }
}

// TODO: let's do our own exp implementation
static inline void addli__compute_exp_on_slice(Addli_USize ndata,
                                               Addli_Float const *const restrict values[ndata],
                                               Addli_Float *const restrict result[ndata]) {
    for (Addli_Offset i = 0; i < ndata; i++) {
        result[i] = expf(values[i]);
    }
}

static inline void addli__backward_exp_on_slice(Addli_USize ndata,
                                                Addli_Float const *const restrict in_grad[ndata],
                                                Addli_Float const *const restrict values[ndata],
                                                Addli_Float *const restrict result[ndata]) {

    for (Addli_Offset i = 0; i < ndata; i++) {
        result[i] += in_grads[i] * values[i];
    }
}

static inline void addli__compute_pow_on_slice(Addli_USize n,
                                               Addli_Float const *const restrict values[n],
                                               int16_t exponent,
                                               Addli_Float *const restrict result[n]) {
    for (Addli_Offset i = 0; i < n; i++) {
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

static inline void addli__backward_pow_on_slice(Addli_USize ndata,
                                                Addli_Float const *const restrict in_grad[ndata],
                                                Addli_Float const *const restrict values[ndata],
                                                Addli_Float const *const restrict bases[ndata],
                                                int16_t exponent,
                                                Addli_Float *const restrict result[ndata]) {
    for (Addli_Offset i = 0; i < ndata; i++) {
        result[i] = in_grads[i] * exponent * (values[i] / bases[i]);
    }
}

// TODO(high-priority): OPTIMIZE!
static inline void addli__compute_matmul_on_slice(Addli_Dim_Size A_nrows,
                                                  Addli_Dim_Size A_ncols,
                                                  Addli_Dim_Size B_nrows,
                                                  Addli_Dim_Size B_ncols,
                                                  Addli_Float const *const restrict A_vals,
                                                  Addli_Float const *const restrict B_vals,
                                                  Addli_Float *const restrict result) {
    for (Addli_Offset result_row = 0; result_row < A_nrows; result_row++) {
        for (Addli_Offset result_col = 0; result_col < B_ncols; result_col++) {
            // result[row, col] = 0
            Addli_Offset result_idx = result_row * B_ncols + result_col;
            result[result_idx] = 0.0f;

            // result[row, col] = sum (A[row, k] * B[k, col])
            for (Addli_Offset k = 0; k < A_ncols; k++) {
                Addli_Offset A_idx = result_row * A_ncols + k;
                Addli_Offset B_idx = k * B_ncols + result_col;

                result[result_idx] += A_vals[A_idx] * B_vals[B_idx];
            }
        }
    }
}

/**
 * This computes A @ B^T
 * TODO(high-priority): OPTIMIZE
 */
static inline void addli__compute_matmul_t_on_slice(Addli_Dim_Size A_nrows,
                                                    Addli_Dim_Size A_ncols,
                                                    Addli_Dim_Size B_nrows,
                                                    Addli_Dim_Size B_ncols,
                                                    Addli_Float const *const restrict A_vals,
                                                    Addli_Float const *const restrict B_vals,
                                                    Addli_Float *const restrict result) {
    for (Addli_Offset result_row = 0; result_row < A_nrows; result_row++) {
        for (Addli_Offset result_col = 0; result_col < B_nrows; result_col++) {
            Addli_Offset result_idx = result_row * B_nrows + result_col;
            result[result_idx] = 0.0f;

            // result[row, col] = sum (A[row, k] * B[col, k])
            for (Addli_Offset k = 0; k < A_ncols; k++) {
                Addli_Offset A_idx = result_row * A_ncols + k;
                Addli_Offset B_idx = result_col * B_ncols + k;

                result[result_idx] += A_vals[A_idx] * B_vals[B_idx];
            }
        }
    }
}

/**
 * This computes A^T @ B
 * TODO(high-priority): OPTIMIZE
 */
static inline void addli__compute_t_matmul_on_slice(Addli_Dim_Size A_nrows,
                                                    Addli_Dim_Size A_ncols,
                                                    Addli_Dim_Size B_nrows,
                                                    Addli_Dim_Size B_ncols,
                                                    Addli_Float const *const restrict A_data,
                                                    Addli_Float const *const restrict B_data,
                                                    Addli_Float *const restrict result) {
    for (Addli_Offset i = 0; i < A_ncols * B_ncols; i++) {
        result[i] = 0.0f;
    }

    for (Addli_Offset result_row = 0; result_row < A_ncols; result_row++) {
        for (Addli_Offset result_col = 0; result_col < B_ncols; result_col++) {
            Addli_Offset result_idx = result_row * B_ncols + result_col;
            result[result_idx] = 0.0f;

            for (Addli_Offset k = 0; k < A_nrows; k++) {
                Addli_Offset A_idx = k * A_ncols + result_row;
                Addli_Offset B_idx = k * B_ncols + result_col;

                result[result_idx] += A_vals[A_idx] * B_vals[B_idx];
            }
        }
    }
}

// TODO: explore cache prefetching for computation loops
void addli_tensor_compute(Addli_Context *ctx,
                          Addli_TID t_id) {
    ADDLI_CHECK(
        if (t_id >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    if (!ctx->topo_ordering) {
        ctx->topo_ordering = (Addli_TID*) ADDLI_CALLOC(ctx->graph.pos, sizeof(Addli_TID));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }
    else if (ctx->tensor_to_compute != t_id) {
        ctx->topo_ordering = (Addli_TID*) ADDLI_REALLOC(ctx->topo_ordering,
                                                        ctx->graph.pos * sizeof(Addli_TID));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }

    ctx->op_data.pos = 0;

    for (Addli_TID_UInt i = 0; i < ctx->nordered; i++) {
        Addli_TID idx = ctx->topo_ordering[i];

        Addli_USize nelems = 1;
        for (Addli_ND_Int d = 0; d < ctx->graph.items[idx].ndims; d++) {
            nelems *= ctx->graph.items[idx].sizes[d];
        }

        ctx->graph.items[idx].value = addli__reserve_float(&ctx->op_data, nelems);

        if (ctx->graph.items[idx].requires_grad) {
            ctx->graph.items[idx].grad = addli__reserve_float(&ctx->op_data, nelems);
            for (Addli_Offset temp = 0; temp < nelems; temp++) {
                ctx->op_data.items[ctx->graph.items[idx].grad + temp] = 0.0f;
            }
        }

        Addli_Tensor t_curr = ctx->graph.items[idx];
        Addli_Float *t_curr_values = &ctx->op_data.items[t_curr.value];

        switch(t_curr.type) {
            case ADDLI_TENSOR_PARAMETER: break;

            case ADDLI_TENSOR_RELU:
            case ADDLI_TENSOR_POW:
            case ADDLI_TENSOR_EXP: {
                Addli_Tensor t_parent = ctx->graph.items[t_curr.parents[0]];

                Addli_Float *parent_values = t_parent.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent.value] :
                                             &ctx->op_data.items[t_parent.value];

                if (ctx->graph.items[idx].type == ADDLI_TENSOR_RELU) {
                    addli__compute_relu_on_slice(num_elems,
                                                 parent_values,
                                                 t_curr_values);
                }
                else if (ctx->graph.items[idx].type == ADDLI_TENSOR_EXP) {
                    addli__compute_exp_on_slice(num_elems,
                                                parent_values,
                                                t_curr_values);
                }
                else if (ctx->graph.items[idx].type == ADDLI_TENSOR_POW) {
                    int16_t exponent = (int16_t) ctx->graph.items[idx].parents[1];
                    addli__compute_pow_on_slice(num_elems,
                                                parent_values,
                                                exponent,
                                                t_curr_values);
                }
            } break;

           case ADDLI_TENSOR_ADD:
           case ADDLI_TENSOR_SUB:
           case ADDLI_TENSOR_ELEM_MUL: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                Addli_Float *parent1_values = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent2.value] :
                                            &ctx->op_data.items[t_parent2.value];

                Addli_USize parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                Addli_USize p1_accum_stride = 1;
                Addli_USize p2_accum_stride = 1;

                for (Addli_NDims d = t_curr.ndims; d > 0; d--) {
                    Addli_Offset p1_offset = d - (t_curr.ndims - t_parent1.ndims) - 1;
                    Addli_Offset p2_offset = d - (t_curr.ndims - t_parent2.ndims) - 1;

                    parent1_strides[d - 1] = t_parent1.sizes[p1_offset] == 1 ? 0 : p1_accum_stride;
                    parent2_strides[d - 1] = t_parent2.sizes[p2_offset] == 1 ? 0 : p2_accum_stride;

                    p1_accum_stride *= t_parent1.sizes[p1_offset];
                    p2_accum_stride *= t_parent2.sizes[p2_offset];
                }

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };

                for (Addli_Offset elem_idx = 0; elem_idx < nelems; elem_idx++) {
                    // TODO: doing the naive thing, I think we can do a slight
                    //       optimization for calculating the offsets as a
                    //       running sum
                    Addli_Offset p1_linear_coord = 0;
                    Addli_Offset p2_linear_coord = 0;

                    for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                        p1_linear_coord += p1_strides[d - 1] * global_tensor_coord[d - 1];
                        p2_linear_coord += p2_strides[d - 1] * global_tensor_coord[d - 1];
                    }

                    if (t_curr.type == ADDLI_TENSOR_ADD) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] +
                                                  parent2_values[p2_linear_coord];
                    }
                    else if (t_curr.type == ADDLI_TENSOR_SUB) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] -
                                                  parent2_values[p2_linear_coord];
                    }
                    else if (t_curr.type == ADDLI_TENSOR_ELEM_MUL) {
                        t_curr_values[elem_idx] = parent1_values[p1_linear_coord] *
                                                  parent2_values[p2_linear_coord];
                    }

                    for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                        global_tensor_coord[d - 1]++;
                        if (global_tensor_coord[d - 1] < t_curr.sizes[d - 1]) break;

                        global_tensor_coord[d - 1] = 0;
                    }
                }
            } break; 

            case ADDLI_TENSOR_MAT_MUL: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                Addli_Float *parent1_data = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent1.value] :
                                            &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_data = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent2.value] :
                                            &ctx->op_data.items[t_parent2.value];

                Addli_Offset parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                Addli_USize p1_accum_stride = 1;
                Addli_USize p2_accum_stride = 1;
                for (Addli_NDims d = t_curr.ndims; d > 0; d--) {
                    Addli_Offset p1_offset = d - (t_curr.ndims - t_parent1.ndims) - 1;
                    Addli_Offset p2_offset = d - (t_curr.ndims - t_parent2.ndims) - 1;

                    parent1_strides[d - 1] = t_parent1.sizes[p1_offset] == 1 ? 0 : p1_accum_stride;
                    parent2_strides[d - 1] = t_parent2.sizes[p2_offset] == 1 ? 0 : p2_accum_stride;

                    p1_accum_stride *= t_parent1.sizes[p1_offset];
                    p2_accum_stride *= t_parent2.sizes[p2_offset];
                }

                Addli_USize num_batches = 1;
                for (Addli_ND_Int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                              t_curr.sizes[t_curr.ndims - 1];

                for (Addli_Offset batch = 0; batch < num_batches; batch++) {
                    // TODO: doing the naive thing, I think we can do a slight
                    //       optimization for calculating the offsets as a
                    //       running sum
                    Addli_Offset p1_linear_coord = 0;
                    Addli_Offset p2_linear_coord = 0;

                    for (Addli_ND_Int d = t_curr.ndims - 2; d > 0; d--) {
                        p1_linear_coord += p1_strides[d - 1] * global_tensor_coord[d - 1];
                        p2_linear_coord += p2_strides[d - 1] * global_tensor_coord[d - 1];
                    }

                    addli__compute_mat_mul_on_slice(t_parent1.sizes[t_parent1.ndims - 2],
                                                    t_parent1.sizes[t_parent1.ndims - 1],
                                                    t_parent2.sizes[t_parent2.ndims - 2],
                                                    t_parent2.sizes[t_parent2.ndims - 1],
                                                    &parent1_data[p1_linear_coord],
                                                    &parent2_data[p2_linear_coord],
                                                    &ctx->op_data.items[batch * result_mat_size]);

                    for (Addli_ND_Int d = t_curr.ndims - 2; d > 0; d--) {
                        global_tensor_coord[d - 1]++;
                        if (global_tensor_coord[d - 1] < t_curr.sizes[d - 1]) break;

                        global_tensor_coord[d - 1] = 0;
                    }
                }

            } break;

            default:
                ADDLI_PANIC("Unknown / unimplemented tensor type.");
                break;
        }
    }
}

void addli_backward(Addli_Context *ctx) {
    ADDLI_CHECK(
        if (ctx->nordered == 0 || !ctx->topo_ordering)
            ADDLI_PANIC("Need addli_tensor_compute on a tensor before calling addli_backward.");
    );

    Addli_Tensor t_last = ctx->graph.items[ctx->topo_ordering[ctx->nordered - 1]];

    ADDLI_CHECK(
        if (!t_last.requires_grad)
            ADDLI_PANIC("Cannot call backward for a tensor that doesn't require gradients.");
        if (t_last.type == ADDLI_TENSOR_PARAMETER)
            ADDLI_PANIC("Cannot do backward pass for parameter tensors.");
    );

    if (t_last.ndims == 0) {
        ctx->op_data.items[t_last.grad] = 1.0f;
    }

    for (Addli_TID_UInt i = ctx->nordered; i > 0; i--) {
        Addli_TID t_id = ctx->topo_ordering[i - 1];
        Addli_Tensor t_curr = ctx->graph.items[t_id];

        Addli_Float *t_curr_values = &ctx->op_data.items[t_curr.value];
        Addli_Float *t_curr_grad = &ctx->op_data.items[t_curr.grad];

        Addli_USize nelems = 1;
        for (Addli_ND_Int d = 0; d < t_curr.ndims; d++) {
            nelems *= t_curr.sizes[d];
        }

        switch(t_curr.type) {
            case ADDLI_TENSOR_PARAMETER: break;

            case ADDLI_TENSOR_RELU:
            case ADDLI_TENSOR_POW:
            case ADDLI_TENSOR_EXP: {
                Addli_Tensor t_parent = ctx->graph.items[t_curr.parents[0]];

                Addli_Float *parent_values = t_parent.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent.value] :
                                             &ctx->op_data.items[t_parent.value];

                Addli_Float *parent_grads = t_parent.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent.grad] :
                                            &ctx->op_data.items[t_parent.grad];

                if (t_curr.type == ADDLI_TENSOR_RELU) {
                    addli__backward_relu_on_slice(nelems,
                                                  t_curr_grad,
                                                  parent_values,
                                                  parent_grads);
                }
                else if (t_curr.type == ADDLI_TENSOR_EXP) {
                    addli__backward_exp_on_slice(nelems,
                                                 t_curr_grad,
                                                 t_curr_values,
                                                 parent_grads);
                }
                else if (t_curr.type == ADDLI_TENSOR_POW) {
                    int16_t exponent = (int16_t) ctx->graph.items[idx].parents[1];
                    addli__backward_pow_on_slice(nelems,
                                                 t_curr_grad,
                                                 t_curr_values,
                                                 exponent,
                                                 parent_values,
                                                 parent_grads);
                }
            } break;

           case ADDLI_TENSOR_ADD:
           case ADDLI_TENSOR_SUB:
           case ADDLI_TENSOR_ELEM_MUL: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                if (!t_parent1.requires_grad && !t_parent2.requires_grad) break;

                Addli_Float *parent1_values = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                              &ctx->param_data.items[t_parent2.value] :
                                              &ctx->op_data.items[t_parent2.value];

                Addli_Float *parent1_grads = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent1.grad] :
                                             &ctx->op_data.items[t_parent1.grad];

                Addli_Float *parent2_grads = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent2.grad] :
                                             &ctx->op_data.items[t_parent2.grad];

                Addli_USize parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                Addli_USize p1_accum_stride = 1;
                Addli_USize p2_accum_stride = 1;

                for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                    Addli_Offset p1_offset = d - (t_curr.ndims - t_parent1.ndims) - 1;
                    Addli_Offset p2_offset = d - (t_curr.ndims - t_parent2.ndims) - 1;

                    parent1_strides[d - 1] = t_parent1.sizes[p1_offset] == 1 ? 0 : p1_accum_stride;
                    parent2_strides[d - 1] = t_parent2.sizes[p2_offset] == 1 ? 0 : p2_accum_stride;

                    p1_accum_stride *= t_parent1.sizes[p1_offset];
                    p2_accum_stride *= t_parent2.sizes[p2_offset];
                }

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };

                for (Addli_Offset elem_idx = 0; elem_idx < num_elems; elem_idx++) {
                    // TODO: doing the naive thing, I think we can do a slight
                    //       optimization for calculating the offsets as a
                    //       running sum
                    Addli_Offset p1_linear_coord = 0;
                    Addli_Offset p2_linear_coord = 0;

                    for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                        p1_linear_coord += p1_strides[d - 1] * global_tensor_coord[d - 1];
                        p2_linear_coord += p2_strides[d - 1] * global_tensor_coord[d - 1];
                    }

                    if (t_curr.type == ADDLI_TENSOR_ADD) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] += t_curr_grad[elem_idx];
                        }
                    }
                    else if (t_curr.type == ADDLI_TENSOR_SUB) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] -= t_curr_grad[elem_idx];
                        }
                    }
                    else if (t_curr.type == ADDLI_TENSOR_ELEM_MUL) {
                        if (t_parent1.requires_grad) {
                            parent1_grads[p1_linear_coord] += t_curr_grad[elem_idx] *
                                                              parent2_values[p2_linear_coord];
                        }
                        if (t_parent2.requires_grad) {
                            parent2_grads[p2_linear_coord] += t_curr_grad[elem_idx] *
                                                              parent1_values[p1_linear_coord];
                        }
                    }

                    for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                        global_tensor_coord[d - 1]++;
                        if (global_tensor_coord[d - 1] < t_curr.sizes[d - 1]) break;

                        global_tensor_coord[d - 1] = 0;
                    }
                }
            } break; 

            case ADDLI_TENSOR_MAT_MUL: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                if (!t_parent1.requires_grad && !t_parent2.requires_grad) break;

                Addli_Float *parent1_values = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                              &ctx->param_data.items[t_parent1.value] :
                                              &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                              &ctx->param_data.items[t_parent2.value] :
                                              &ctx->op_data.items[t_parent2.value];

                Addli_Float *parent1_grads = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent1.grad] :
                                             &ctx->op_data.items[t_parent1.grad];

                Addli_Float *parent2_grads = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent2.grad] :
                                             &ctx->op_data.items[t_parent2.grad];

                Addli_USize parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                Addli_Offset p1_accum_stride = 1;
                Addli_Offset p2_accum_stride = 1;
                for (Addli_ND_Int d = t_curr.ndims; d > 0; d--) {
                    Addli_Offset p1_offset = d - (t_curr.ndims - t_parent1.ndims) - 1;
                    Addli_Offset p2_offset = d - (t_curr.ndims - t_parent2.ndims) - 1;

                    parent1_strides[d - 1] = t_parent1.sizes[p1_offset] == 1 ? 0 : p1_accum_stride;
                    parent2_strides[d - 1] = t_parent2.sizes[p2_offset] == 1 ? 0 : p2_accum_stride;

                    p1_accum_stride *= t_parent1.sizes[p1_offset];
                    p2_accum_stride *= t_parent2.sizes[p2_offset];
                }

                Addli_Offset num_batches = 1;
                for (Addli_ND_Int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };

                Addli_USize result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                              t_curr.sizes[t_curr.ndims - 1];

                Addli_USize p1_mat_size = t_parent1.sizes[t_parent1.ndims - 2] *
                                          t_parent1.sizes[t_parent1.ndims - 1];

                Addli_USize p2_mat_size = t_parent2.sizes[t_parent2.ndims - 2] *
                                          t_parent2.sizes[t_parent2.ndims - 1];

                Addli_Offset scratch_idx = addli__reserve_float(
                    ctx->op_data,
                    ADDLI_MAX(p1_mat_size, p2_mat_size)
                );

                Addli_Float *scratch_buff = ctx->op_data.items[scratch_idx];

                for (Addli_Offset batch = 0; batch < num_batches; batch++) {
                    // TODO: doing the naive thing, I think we can do a slight
                    //       optimization for calculating the offsets as a
                    //       running sum
                    Addli_Offset p1_linear_coord = 0;
                    Addli_Offset p2_linear_coord = 0;

                    for (Addli_NDims d = t_curr.ndims - 2; d > 0; d--) {
                        p1_linear_coord += p1_strides[d - 1] * global_tensor_coord[d - 1];
                        p2_linear_coord += p2_strides[d - 1] * global_tensor_coord[d - 1];
                    }

                    if (t_parent1.requires_grad) {
                        addli__compute_matmul_t_on_slice(t_curr.sizes[t_curr.ndims - 2],
                                                         t_curr.sizes[t_curr.ndims - 1],
                                                         t_parent2.sizes[t_parent2.ndims - 2],
                                                         t_parent2.sizes[t_parent2.ndims - 1],
                                                         t_curr_grad[batch * result_mat_size],
                                                         parent2_grads[p2_linear_coord],
                                                         scratch_buff);

                        for (Addli_Offset temp = 0; temp < p1_mat_size; temp++) {
                            parent1_grads[p1_linear_coord + temp] += scratch_buff[temp];
                        }

                        ctx->op_data.pos = scratch_idx;
                    }

                    if (t_parent2.requires_grad) {
                        addli__compute_t_matmul_on_slice(t_parent1.sizes[t_parent1.ndims - 2],
                                                         t_parent1.sizes[t_parent1.ndims - 1],
                                                         t_curr.sizes[t_curr.ndims - 2],
                                                         t_curr.sizes[t_curr.ndims - 1],
                                                         parent1_values[p1_linear_coord],
                                                         t_curr_grad[batch * result_mat_size],
                                                         scratch_buff);

                        for (Addli_Offset temp = 0; temp < p2_mat_size; temp++) {
                            parent2_grads[p2_linear_coord + temp] += scratch_buff[temp];
                        }

                    }

                    for (Addli_ND_Int d = t_curr.ndims - 2; d > 0; d--) {
                        global_tensor_coord[d - 1]++;
                        if (global_tensor_coord[d - 1] < t_curr.sizes[d - 1]) break;

                        global_tensor_coord[d - 1] = 0;
                    }
                }

                ctx->op_data.pos = scratch_idx;
            } break;

            default:
                ADDLI_PANIC("Unknown / unimplemented tensor type.");
                break;
        }
    }

}

void addli_print_graphviz(FILE* file, Addli_Compute_Context ctx) {

    Addli_TID *topo_ordering = (Addli_TID*) ADDLI_CALLOC(ctx.graph.pos,
                                                                           sizeof(Addli_TID));
    Addli_TID n = addli__topo_sort(&ctx.graph, ctx.graph.pos - 1, topo_ordering);

    fprintf(file, "digraph addli_graph {\n");
    for (Addli_TID i = 0; i < n; i++) {
        Addli_Tensor t = ctx.graph.items[topo_ordering[i]];
        switch (t.type) {
            case ADDLI_TENSOR_PARAMETER: {
                fprintf(file,
                        "  Node_%d[label=\"#%d:Parameter",
                        topo_ordering[i],
                        topo_ordering[i]);
                fprintf(file, "<");
                for (Addli_Num_Dim_Int_Type i = 0; i < t.num_dims; i++) {
                    fprintf(file, "%d", t.sizes[i]);
                    if (i == t.num_dims - 1)
                        fprintf(file, ">");
                    else
                        fprintf(file, ",");
                }
                fprintf(file, "\", shape=\"box\"];\n");
            } break;
            case ADDLI_TENSOR_ADD: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Add(#%d, #%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0],
                    t.parents[1]);
            } break;
            case ADDLI_TENSOR_SUB: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Sub(#%d, #%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0],
                    t.parents[1]);
            } break;
            case ADDLI_TENSOR_ELEM_MUL: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Hadamard(#%d, #%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0],
                    t.parents[1]);
            } break;
            case ADDLI_TENSOR_MAT_MUL: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Matmul(#%d, #%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0],
                    t.parents[1]);
            } break;
            case ADDLI_TENSOR_RELU: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Relu(#%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0]);
            } break;
            case ADDLI_TENSOR_POW_INT: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:IntPow(#%d, %d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0],
                    t.parents[1]);
            } break;
            case ADDLI_TENSOR_EXP: {
                fprintf(file,
                    "  Node_%d[label=\"#%d:Exp(#%d)\", shape=\"oval\"];\n",
                    topo_ordering[i],
                    topo_ordering[i],
                    t.parents[0]);
            } break;
            default: {
                fprintf(file,
                        "  Node_%d[label=\"%s\", shape=\"oval\"];\n",
                        topo_ordering[i],
                        ADDLI_TENSOR_TYPE_AS_STR[t.type]);
            } break;
        }
    }

    for (Addli_TID i = 0; i < n; i++) {
        Addli_TID reversed = n - i - 1;
        Addli_Tensor t = ctx.graph.items[topo_ordering[reversed]];
        if (t.type != ADDLI_TENSOR_PARAMETER) {
            fprintf(file,
                    "  Node_%d -> Node_%d;\n",
                    t.parents[0],
                    topo_ordering[reversed]);
            if (ADDLI_TENSOR_HAS_SECOND_PARENT(t.type)) {
            fprintf(file,
                    "  Node_%d -> Node_%d;\n",
                    t.parents[1],
                    topo_ordering[reversed]);
            }
        }
    }

    fprintf(file, "}");

    ADDLI_FREE(topo_ordering);
}

#endif
