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
    X(ADDLI_TENSOR_TRANSPOSE)                                                  \
    X(ADDLI_TENSOR_RESHAPE)                                                    \
    X(ADDLI_TENSOR_SUM)                                                        \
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

typedef uint32_t            Addli_Offset;
typedef Addli_Offset        Addli_USize;
typedef uint16_t            Addli_Dim_Size;
typedef uint16_t            Addli_Tensor_ID;
typedef Addli_Tensor_ID     Addli_Tensor_ID_UInt;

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
    Addli_Tensor_ID     parents[2];
    Addli_Tensor_Type   type;
    bool                requires_grad;
    int8_t              ndims;
} Addli_Tensor;

#ifndef ADDLI_TENSOR_ARRAY_INIT_CAP
#   define ADDLI_TENSOR_ARRAY_INIT_CAP 64
#endif

typedef struct {
    Addli_Tensor            *items;
    Addli_Tensor_ID_UInt    capacity;
    Addli_Tensor_ID_UInt    pos;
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
    Addli_Tensor_Array      graph;
    Addli_Float_Array       param_data;
    Addli_Float_Array       op_data;
    Addli_Tensor_ID         tensor_to_compute;
    Addli_Tensor_ID         *topo_ordering;
    Addli_Tensor_ID_UInt    nordered;
} Addli_Context;

// TODO: maybe consider writing custom wrapper allocation function around
//       malloc / calloc to ensure cache alignment of our data so that if we
//       decide to pursue multithreading we can avoid false sharing. This also
//       allows us to have support for custom alignment requirements


Addli_Tensor_ID addli__push_tensor(Addli_Tensor_Array *arr,
                                   Addli_Tensor       t);

Addli_Offset addli__reserve_float(Addli_Float_Array *arr,
                                  Addli_USize       n);

Addli_Tensor_ID_UInt addli__topo_sort(Addli_Tensor_Array *arr,
                                      Addli_Tensor_ID    start,
                                      Addli_Tensor_ID    result[static restrict arr->pos]);

Addli_Tensor_ID addli_tensor_from_data(Addli_Context     *ctx,
                                       Addli_USize       n,
                                       const Addli_Float data[n],
                                       int               ndims,
                                       Addli_Dim_Size    sizes[ndims]);

Addli_Tensor_ID addli_tensor_zeros(Addli_Context  *ctx,
                                   int            ndims,
                                   Addli_Dim_Size sizes[ndims],
                                   bool           req_grad);

Addli_Tensor_ID addli_tensor_ones(Addli_Context  *ctx,
                                  int            ndims,
                                  Addli_Dim_Size sizes[ndims],
                                  bool           req_grad);

Addli_Tensor_ID addli_tensor_add(Addli_Context   *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b);

Addli_Tensor_ID addli_tensor_sub(Addli_Context   *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b);

Addli_Tensor_ID addli_tensor_mul(Addli_Context   *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b);

Addli_Tensor_ID addli_tensor_matmul(Addli_Context   *ctx,
                                    Addli_Tensor_ID a,
                                    Addli_Tensor_ID b);

Addli_Tensor_ID addli_tensor_relu(Addli_Context   *ctx,
                                  Addli_Tensor_ID a);

Addli_Tensor_ID addli_tensor_pow(Addli_Context   *ctx,
                                 Addli_Tensor_ID a,
                                 int16_t         pow);

Addli_Tensor_ID addli_tensor_exp(Addli_Context   *ctx,
                                 Addli_Tensor_ID a);

Addli_Tensor_ID addli_tensor_transpose(Addli_Context   *ctx,
                                       Addli_Tensor_ID a,
                                       int             dim1,
                                       int             dim2);

Addli_Tensor_ID addli_tensor_reshape(Addli_Context   *ctx,
                                     Addli_Tensor_ID a,
                                     int             new_ndim,
                                     Addli_Dim_Size  new_sizes[new_ndim]);

Addli_Tensor_ID addli_tensor_sum(Addli_Context   *ctx,
                                 Addli_Tensor_ID a,
                                 int             ndims,
                                 const int       dims[ndims],
                                 bool            keep_dims);

// TODO: implement nn model api
// TODO: implement optimizer
// TODO: implement data loaders?

void addli_set_param_value(Addli_Context *ctx,
                           Addli_Tensor_ID     t_id,
                           Addli_Float   *data);

void addli_tensor_compute(Addli_Context   *ctx,
                          Addli_Tensor_ID t_id);

void addli_backward(Addli_Context *ctx);

void addli_print_graphviz(FILE* file, Addli_Context ctx);

static Addli_Context *_g_ctx = NULL;

#define ADDLI_BEGIN(ctx) _g_ctx = (ctx)
#define ADDLI_END() _g_ctx = NULL

#define ADDLI_ONES(req_grad, ...)                                                                  \
    addli_tensor_ones(                                                                             \
        _g_ctx,                                                                                    \
        (sizeof((Addli_Dim_Size[]){__VA_ARGS__}) / sizeof((Addli_Dim_Size[]){__VA_ARGS__}[0])),    \
        (Addli_Dim_Size[]){__VA_ARGS__}, \
        req_grad)

#define ADDLI_ZEROS(req_grad, ...)                                                                 \
    addli_tensor_zeros(                                                                            \
        _g_ctx,                                                                                    \
        (sizeof((Addli_Dim_Size[]){__VA_ARGS__}) / sizeof((Addli_Dim_Size[]){__VA_ARGS__}[0])),    \
        (Addli_Dim_Size[]){__VA_ARGS__},                                                           \
        req_grad)

#define ADDLI_SCALAR_ZERO(req_grad) addli_tensor_zeros(_g_ctx, 0, NULL, req_grad)
#define ADDLI_SCALAR_ONE(req_grad) addli_tensor_ones(_g_ctx, 0, NULL, req_grad)

#define ADDLI_ADD(a, b) addli_tensor_add(_g_ctx, (a), (b))
#define ADDLI_SUB(a, b) addli_tensor_sub(_g_ctx, (a), (b))
#define ADDLI_MUL(a, b) addli_tensor_mul(_g_ctx, (a), (b))
#define ADDLI_MATMUL(a, b) addli_tensor_matmul(_g_ctx, (a), (b))
#define ADDLI_RELU(a) addli_tensor_relu(_g_ctx, (a))
#define ADDLI_POW(a, p) addli_tensor_pow(_g_ctx, (a), (p))
#define ADDLI_EXP(a) addli_tensor_exp(_g_ctx, (a))

#define ADDLI_COMPUTE(a) addli_tensor_compute(_g_ctx, (a))

#define ADDLI_WITH_CTX(ctx, ...)                                               \
    do {                                                                       \
        _g_ctx = (ctx);                                                        \
        __VA_ARGS__                                                            \
        _g_ctx = NULL;                                                         \
    } while(0)

#endif


#ifdef ADDLI_IMPLEMENTATION

Addli_Tensor_ID addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor t) {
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

    Addli_Tensor_ID_UInt pos = arr->pos++;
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

    // TODO: we can calculate the next power of 2 that fits our data rather than loop
    while ((uint64_t)arr->pos + (uint64_t)n >= (uint64_t)arr->capacity) {
        ADDLI_CHECK(
            if (arr->capacity & 0x80000000 != 0) arr->capacity = UINT32_MAX / 2;
        );
        arr->capacity *= 2;
    }

    arr->items = (Addli_Float*) ADDLI_REALLOC(arr->items, arr->capacity * sizeof(Addli_Float));
    if (!arr->items) ADDLI_PANIC("Could not allocate memory for float array.");

    Addli_Offset pos = arr->pos;
    arr->pos += n;
    return pos;
}

Addli_Tensor_ID_UInt addli__topo_sort(Addli_Tensor_Array *arr,
                                      Addli_Tensor_ID t_id,
                                      Addli_Tensor_ID result[arr->pos]) {
    ADDLI_CHECK(
        if (t_id >= arr->pos) ADDLI_PANIC("Index out of bounds for topo_sort.");
    );

    bool *visited = (bool*) ADDLI_CALLOC(arr->pos, sizeof(bool));
    if (!visited) ADDLI_PANIC("Couldn't allocate memory :(");
    for (Addli_Tensor_ID_UInt i = 0; i < arr->pos; i++) {
        visited[i] = false;
    }

    Addli_Tensor_ID_UInt stack_count = 0;
    Addli_Tensor_ID_UInt result_idx = 0;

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

Addli_Tensor_ID addli_tensor_from_data(Addli_Context *ctx,
                                       Addli_USize n,
                                       const Addli_Float data[n],
                                       int ndims,
                                       Addli_Dim_Size sizes[ndims]) {
    if (ndims > ADDLI_MAX_NUM_DIMS) {
        ADDLI_PANIC("Can't exceed maximum number of dimensions allowed "
                    ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { 0, 0 },
        .type = ADDLI_TENSOR_PARAMETER,
        .requires_grad = false,
        .ndims = ndims
    };

    Addli_USize nelems = 1;
    for (int d = 0; d < ndims; d++) {
        t.sizes[d] = sizes[d];
        nelems *= sizes[d];
    }

    if (nelems != n) {
        ADDLI_PANIC("Dimension sizes must match the total number of elements.");
    }

    t.value = addli__reserve_float(&ctx->param_data, nelems);

    for (Addli_Offset i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_Tensor_ID addli_tensor_zeros(Addli_Context *ctx,
                                   int ndims,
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
    for (int d = 0; d < ndims; d++) {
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
            ctx->param_data.items[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

Addli_Tensor_ID addli_tensor_ones(Addli_Context *ctx,
                                  int ndims,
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
    for (int d = 0; d < ndims; d++) {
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
            ctx->param_data.items[t.grad + i] = 0.0f;
        }
    }

    return addli__push_tensor(&ctx->graph, t);
}

static void addli__broacast_dim_sizes_elem_wise(Addli_Tensor const *const restrict t_a,
                                                Addli_Tensor const *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    int d_a = t_a->ndims;
    int d_b = t_b->ndims;
    int d_r = ADDLI_MAX(d_a, d_b);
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

Addli_Tensor_ID addli_tensor_add(Addli_Context *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b) {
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

Addli_Tensor_ID addli_tensor_sub(Addli_Context *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b) {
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

Addli_Tensor_ID addli_tensor_mul(Addli_Context *ctx,
                                 Addli_Tensor_ID a,
                                 Addli_Tensor_ID b) {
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

static void addli__broadcast_dim_sizes_mat_wise(Addli_Tensor const *const restrict t_a,
                                                Addli_Tensor const *const restrict t_b,
                                                Addli_Tensor *const restrict result) {
    int d_a = t_a->ndims;
    int d_b = t_b->ndims;
    int d_r = ADDLI_MAX(d_a, d_b); 
    result->ndims = d_r;

    ADDLI_CHECK(
        if (t_a->sizes[d_a - 1] != t_b->sizes[d_b - 2]) ADDLI_PANIC("Incompatible matrix sizes");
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

Addli_Tensor_ID addli_tensor_matmul(Addli_Context *ctx,
                                    Addli_Tensor_ID a,
                                    Addli_Tensor_ID b) {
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

Addli_Tensor_ID addli_tensor_relu(Addli_Context *ctx,
                                  Addli_Tensor_ID a) {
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

    for (int d = 0; d < t_a.ndims; d++) {
        t_relu.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_relu);
}

Addli_Tensor_ID addli_tensor_pow(Addli_Context *ctx,
                                 Addli_Tensor_ID a,
                                 int16_t pow) {
    ADDLI_CHECK(
        if (a >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_pow = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, (Addli_Tensor_ID) pow },
        .type = ADDLI_TENSOR_POW,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    for (int d = 0; d < t_a.ndims; d++) {
        t_pow.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_pow);
}

Addli_Tensor_ID addli_tensor_exp(Addli_Context *ctx,
                                 Addli_Tensor_ID a) {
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

    for (int d = 0; d < t_a.ndims; d++) {
        t_exp.sizes[d] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_exp);
}

Addli_Tensor_ID addli_tensor_transpose(Addli_Context *ctx,
                                       Addli_Tensor_ID a,
                                       int dim1,
                                       int dim2) {
    if (dim1 >= ADDLI_MAX_NUM_DIMS || dim2 >= ADDLI_MAX_NUM_DIMS) {
        ADDLI_PANIC("Dimsion index out of bounds. Can't exceed maximum number of dimensions allowed "
                    ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t_a = ctx->graph.items[a];

    if (dim1 == -1) {
        dim1 = t_a.ndims - 1;
    }
    
    if (dim2 == -1) {
        dim2 == t_a.ndims - 1;
    }

    if (dim1 < 0 || dim2 < 0) {
        ADDLI_PANIC("Can't have negative dimension index other than -1.");
    }

    Addli_Tensor t_trans = (Addli_Tensor) {
        .value = t_a.value,
        .grad = t_a.grad,
        .sizes = { 0 },
        .parents = { a, (Addli_Tensor_ID_UInt) ((dim2 << 8) | dim1) },
        .type = ADDLI_TENSOR_TRANSPOSE,
        .requires_grad = t_a.requires_grad,
        .ndims = t_a.ndims
    };

    for (int d = 0; d < t_a.ndims; d++) {
        t_trans.sizes[d] = t_a.sizes[d];
    }

    t_trans.sizes[dim1] = t_a.sizes[dim2];
    t_trans.sizes[dim2] = t_a.sizes[dim1];

    return addli__push_tensor(&ctx->graph, t_trans);
}

Addli_Tensor_ID addli_tensor_reshape(Addli_Context  *ctx,
                                     Addli_Tensor_ID a,
                                     int new_ndim,
                                     Addli_Dim_Size new_sizes[new_ndim]) {
    if (new_ndim > ADDLI_MAX_NUM_DIMS) {
        ADDLI_PANIC("Can't exceed maximum number of dimensions allowed "
                    ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    }

    Addli_Tensor t_a = ctx->graph.items[a];

    Addli_Tensor t_reshape = (Addli_Tensor) {
        .value = t_a.value,
        .grad = t_a.grad,
        .sizes = { 0 },
        .parents = { a, 0 },
        .type = ADDLI_TENSOR_RESHAPE,
        .requires_grad = t_a.requires_grad,
        .ndims = new_ndim
    };

    Addli_USize nelems = 1;
    for (int d = 0; d < t_a.ndims; d++) {
        if (t_a.sizes[d] == -1) continue;
        nelems *= t_a.sizes[d];
    }

    int infer_dim = -1;
    Addli_USize new_nelems = 1;
    for (int d = 0; d < new_ndim; d++) {
        if (new_sizes[d] == -1 && infer_dim == -1) {
            infer_dim = d;
            continue;
        }
        else {
            ADDLI_PANIC("Only one dimension can be infered. Can't pass multiple -1 for reshape.");
        }
        t_reshape.sizes[d] = new_sizes[d];
        new_nelems *= new_sizes[d];
    }

    if (infer_dim != -1) {
        t_reshape.sizes[infer_dim] = nelems / new_nelems;
        new_nelems *= t_reshape.sizes[infer_dim];
    }

    if (new_nelems != nelems) {
        ADDLI_PANIC("New dimension sizes must match number of existing elements.");
    }

    return addli__push_tensor(&ctx->graph, t_reshape);
}

Addli_Tensor_ID addli_tensor_sum(Addli_Context *ctx,
                                 Addli_Tensor_ID a,
                                 int ndims,
                                 const int dims[ndims],
                                 bool keep_dims) {
    Addli_Tensor t_a = ctx->graph.items[a];

    if (ndims > t_a.ndims) {
        ADDLI_PANIC("Cannot sum over more dimensions than a tensor has.");
    }

    Addli_Tensor t_sum = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { 0 },
        .parents = { a, 0 },
        .type = ADDLI_TENSOR_SUM,
        .requires_grad = t_a.requires_grad,
        .ndims = 0
    };

    unsigned int mask = 0;

    if (ndims <= 0) {
        mask = (1U << t_a.ndims) - 1;
        t_sum.parents[1] = (Addli_Tensor_ID_UInt) mask;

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

    t_sum.parents[1] = (Addli_Tensor_ID_UInt) mask;

    if (keep_dims) {
        t_sum.ndims = t_a.ndims;
    }
    else {
        // TODO: make this cross compiler
        t_sum.ndims = t_a.ndims - __builtin_popcount(mask);
    }

    int sum_dim = 0;
    for (int d = 0; d < t_a.ndims; d++) {
        if (mask & (1U << d)) {
            if (keep_dims) t_sum.sizes[sum_dim++] = 1;
            else continue;
        }
        t_sum.sizes[sum_dim++] = t_a.sizes[d];
    }

    return addli__push_tensor(&ctx->graph, t_sum);
}

void addli_set_param_value(Addli_Context *ctx,
                           Addli_Tensor_ID t_id,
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
    for (int d = 0; d < t.ndims; d++) {
        nelems *= t.sizes[d];
    }

    for (Addli_Offset i = 0; i < nelems; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }
}

static inline void addli__calc_strides(int ndims,
                                       Addli_Dim_Size sizes[restrict static ndims],
                                       int result_ndims,
                                       Addli_USize result[restrict static result_ndims]) {
    ADDLI_CHECK(
        if (ndims > ADDLI_MAX_NUM_DIMS || result_ndims > ADDLI_MAX_NUM_DIMS)
            ADDLI_PANIC("Cannot have tensors with dimension greater than " ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    );

    if (result_ndims == 0) return;

    Addli_USize accum_stride = 1;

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

static inline void addli__compute_relu_on_slice(Addli_USize n,
                                                const Addli_Float values[restrict static n],
                                                Addli_Float result[restrict static n]) {
    for (Addli_Offset i = 0; i < n; i++) {
        result[i] = ADDLI_MAX(0, values[i]);
    }
}

static inline void addli__backward_relu_on_slice(Addli_USize n,
                                                 const Addli_Float in_grads[restrict static n],
                                                 const Addli_Float values[restrict static n],
                                                 Addli_Float result[restrict static n]) {
    for (Addli_Offset i = 0; i < n; i++) {
        result[i] += values[i] > 0 ?
                     in_grads[i] :
                     0;
    }
}

// TODO: let's do our own exp implementation
static inline void addli__compute_exp_on_slice(Addli_USize n,
                                               const Addli_Float values[restrict static n],
                                               Addli_Float result[restrict static n]) {
    for (Addli_Offset i = 0; i < n; i++) {
        result[i] = expf(values[i]);
    }
}

static inline void addli__backward_exp_on_slice(Addli_USize n,
                                                const Addli_Float in_grads[restrict static n],
                                                const Addli_Float values[restrict static n],
                                                Addli_Float result[restrict static n]) {
    for (Addli_Offset i = 0; i < n; i++) {
        result[i] += in_grads[i] * values[i];
    }
}

static inline void addli__compute_pow_on_slice(Addli_USize n,
                                               Addli_Float values[restrict static n],
                                               int16_t exponent,
                                               Addli_Float result[restrict static n]) {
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

static inline void addli__backward_pow_on_slice(Addli_USize n,
                                                const Addli_Float in_grads[restrict static n],
                                                const Addli_Float values[restrict static n],
                                                const Addli_Float bases[restrict static n],
                                                int16_t exponent,
                                                Addli_Float result[restrict static n]) {
    for (Addli_Offset i = 0; i < n; i++) {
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
                                                    const Addli_Float *const restrict A_vals,
                                                    const Addli_Float *const restrict B_vals,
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

static void addli__advance_coordinates(int ndims,
                                       Addli_Dim_Size global_coordinates[ndims],
                                       const Addli_Dim_Size global_sizes[ndims],
                                       const Addli_Offset strides1[static restrict ndims],
                                       const Addli_Offset strides2[static restrict ndims],
                                       Addli_Offset *const linear_coordinate1,
                                       Addli_Offset *const linear_coordinate2) {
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

// TODO: explore cache prefetching for computation loops
void addli_tensor_compute(Addli_Context *ctx,
                          Addli_Tensor_ID t_id) {
    ADDLI_CHECK(
        if (t_id >= ctx->graph.pos) ADDLI_PANIC("Tensor index out of bounds.");
    );

    if (!ctx->topo_ordering) {
        ctx->topo_ordering = (Addli_Tensor_ID*) ADDLI_CALLOC(ctx->graph.pos,
                                                             sizeof(Addli_Tensor_ID));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }
    else if (ctx->tensor_to_compute != t_id) {
        ctx->topo_ordering =
            (Addli_Tensor_ID*) ADDLI_REALLOC(ctx->topo_ordering,
                                             ctx->graph.pos * sizeof(Addli_Tensor_ID));
        ctx->tensor_to_compute = t_id;
        ctx->nordered = addli__topo_sort(&ctx->graph, ctx->tensor_to_compute, ctx->topo_ordering);
    }

    ctx->op_data.pos = 0;

    for (Addli_Tensor_ID_UInt i = 0; i < ctx->nordered; i++) {
        Addli_Tensor_ID idx = ctx->topo_ordering[i];

        if (ctx->graph.items[idx].type == ADDLI_TENSOR_PARAMETER) continue;

        if (ctx->graph.items[idx].type == ADDLI_TENSOR_TRANSPOSE ||
            ctx->graph.items[idx].type == ADDLI_TENSOR_RESHAPE) {
            Addli_Tensor_ID parent1_id = ctx->graph.items[idx].parents[0];

            ctx->graph.items[idx].value = ctx->graph.items[parent1_id].value;
            ctx->graph.items[idx].grad = ctx->graph.items[parent1_id].grad;

            continue;
        }

        Addli_USize nelems = 1;
        for (int d = 0; d < ctx->graph.items[idx].ndims; d++) {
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
            case ADDLI_TENSOR_PARAMETER:
            case ADDLI_TENSOR_TRANSPOSE:
            case ADDLI_TENSOR_RESHAPE: {
            } break;

            case ADDLI_TENSOR_SUM:
            case ADDLI_TENSOR_RELU:
            case ADDLI_TENSOR_POW:
            case ADDLI_TENSOR_EXP: {
                Addli_Tensor t_parent = ctx->graph.items[t_curr.parents[0]];

                Addli_Float *parent_values = t_parent.type == ADDLI_TENSOR_PARAMETER ?
                                             &ctx->param_data.items[t_parent.value] :
                                             &ctx->op_data.items[t_parent.value];

                if (t_curr.type == ADDLI_TENSOR_SUM) {
                    unsigned int mask = (unsigned int) t_curr.parents[1];

                    Addli_USize parent_nelems = 1;
                    Addli_USize t_curr_stride = 1;
                    Addli_USize t_curr_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                    for (int d = t_parent.ndims - 1; d >= 0; d--) {
                        parent_nelems *= t_parent.sizes[d];

                        t_curr_strides[d] = (mask & (1U << d))? 0 : t_curr_stride;
                        t_curr_stride *= t_parent.sizes[d];
                    }

                    Addli_Offset t_curr_tensor_coordinates[ADDLI_MAX_NUM_DIMS] = { 0 };
                    Addli_Offset t_curr_linear_coordinate = 0;

                    for (Addli_Offset i = 0; i < parent_nelems; i++) {
                        t_curr_values[t_curr_linear_coordinate] += parent_values[i];

                        for (int dim = t_parent.ndims - 1; dim >=0; dim--) {
                            t_curr_tensor_coordinates[dim]++;

                            if (t_curr_tensor_coordinates[dim] < t_parent.sizes[dim]) {
                                t_curr_linear_coordinate += t_curr_strides[dim];
                                break;
                            }

                            t_curr_linear_coordinate -= (t_curr_tensor_coordinates[dim] - 1) *
                                                        t_curr_strides[dim];
                            t_curr_tensor_coordinates[dim] = 0;
                        }
                    }
                    break;
                }
                else if (t_curr.type == ADDLI_TENSOR_RELU) {
                    addli__compute_relu_on_slice(nelems,
                                                 parent_values,
                                                 t_curr_values);
                }
                else if (t_curr.type == ADDLI_TENSOR_EXP) {
                    addli__compute_exp_on_slice(nelems,
                                                parent_values,
                                                t_curr_values);
                }
                else if (t_curr.type == ADDLI_TENSOR_POW) {
                    int16_t exponent = (int16_t) ctx->graph.items[idx].parents[1];
                    addli__compute_pow_on_slice(nelems,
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

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset p1_linear_coord = 0;
                Addli_Offset p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);

                for (Addli_Offset elem_idx = 0; elem_idx < nelems; elem_idx++) {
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

                    addli__advance_coordinates(t_curr.ndims,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
                }
            } break; 

            case ADDLI_TENSOR_MAT_MUL: {
                Addli_Tensor t_parent1 = ctx->graph.items[t_curr.parents[0]];
                Addli_Tensor t_parent2 = ctx->graph.items[t_curr.parents[1]];

                Addli_Float *parent1_values = t_parent1.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent1.value] :
                                            &ctx->op_data.items[t_parent1.value];

                Addli_Float *parent2_values = t_parent2.type == ADDLI_TENSOR_PARAMETER ?
                                            &ctx->param_data.items[t_parent2.value] :
                                            &ctx->op_data.items[t_parent2.value];



                Addli_USize num_batches = 1;
                for (int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                Addli_USize result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                              t_curr.sizes[t_curr.ndims - 1];

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset p1_linear_coord = 0;
                Addli_Offset p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);

                for (Addli_Offset batch = 0; batch < num_batches; batch++) {
                    addli__compute_matmul_on_slice(t_parent1.sizes[t_parent1.ndims - 2],
                                                   t_parent1.sizes[t_parent1.ndims - 1],
                                                   t_parent2.sizes[t_parent2.ndims - 2],
                                                   t_parent2.sizes[t_parent2.ndims - 1],
                                                   &parent1_values[p1_linear_coord],
                                                   &parent2_values[p2_linear_coord],
                                                   &t_curr_values[batch * result_mat_size]);

                    addli__advance_coordinates(t_curr.ndims,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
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

    for (Addli_Tensor_ID_UInt i = ctx->nordered; i > 0; i--) {
        Addli_Tensor_ID t_id = ctx->topo_ordering[i - 1];
        Addli_Tensor t_curr = ctx->graph.items[t_id];

        if (!t_curr.requires_grad) continue;

        Addli_Float *t_curr_values = &ctx->op_data.items[t_curr.value];
        Addli_Float *t_curr_grad = &ctx->op_data.items[t_curr.grad];

        Addli_USize nelems = 1;
        for (int d = 0; d < t_curr.ndims; d++) {
            nelems *= t_curr.sizes[d];
        }

        switch(t_curr.type) {
            case ADDLI_TENSOR_PARAMETER:
            case ADDLI_TENSOR_RESHAPE:
            case ADDLI_TENSOR_TRANSPOSE: break;

            case ADDLI_TENSOR_SUM:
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

                // TODO: think about where we want to move this to its own inlined function or not
                if (t_curr.type == ADDLI_TENSOR_SUM) {
                    unsigned int mask = (unsigned int) t_curr.parents[1];

                    Addli_USize parent_nelems = 1;
                    Addli_USize t_curr_stride = 1;
                    Addli_USize t_curr_strides[ADDLI_MAX_NUM_DIMS] = { 0 };

                    for (int d = t_parent.ndims - 1; d >= 0; d--) {
                        parent_nelems *= t_parent.sizes[d];

                        t_curr_strides[d] = (mask & (1U << d))? 0 : t_curr_stride;
                        t_curr_stride *= t_parent.sizes[d];
                    }

                    Addli_Offset t_curr_tensor_coordinates[ADDLI_MAX_NUM_DIMS] = { 0 };
                    Addli_Offset t_curr_linear_coordinate = 0;

                    for (Addli_Offset i = 0; i < parent_nelems; i++) {
                        parent_grads[i] += t_curr_grad[t_curr_linear_coordinate];

                        for (int dim = t_parent.ndims - 1; dim >=0; dim--) {
                            t_curr_tensor_coordinates[dim]++;

                            if (t_curr_tensor_coordinates[dim] < t_parent.sizes[dim]) {
                                t_curr_linear_coordinate += t_curr_strides[dim];
                                break;
                            }

                            t_curr_linear_coordinate -= (t_curr_tensor_coordinates[dim] - 1) *
                                                        t_curr_strides[dim];
                            t_curr_tensor_coordinates[dim] = 0;
                        }
                    }
                }
                else if (t_curr.type == ADDLI_TENSOR_RELU) {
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
                    int16_t exponent = (int16_t) ctx->graph.items[t_id].parents[1];
                    addli__backward_pow_on_slice(nelems,
                                                 t_curr_grad,
                                                 t_curr_values,
                                                 parent_values,
                                                 exponent,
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

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset parent1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset parent2_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset p1_linear_coord = 0;
                Addli_Offset p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);


                for (Addli_Offset elem_idx = 0; elem_idx < nelems; elem_idx++) {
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

                    addli__advance_coordinates(t_curr.ndims,
                                               global_tensor_coord,
                                               t_curr.sizes,
                                               parent1_strides,
                                               parent2_strides,
                                               &p1_linear_coord,
                                               &p2_linear_coord);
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


                Addli_Offset num_batches = 1;
                for (int d = 0; d < t_curr.ndims - 2; d++) {
                    num_batches *= t_curr.sizes[d];
                }

                Addli_USize result_mat_size = t_curr.sizes[t_curr.ndims - 2] *
                                              t_curr.sizes[t_curr.ndims - 1];

                Addli_USize p1_mat_size = t_parent1.sizes[t_parent1.ndims - 2] *
                                          t_parent1.sizes[t_parent1.ndims - 1];

                Addli_USize p2_mat_size = t_parent2.sizes[t_parent2.ndims - 2] *
                                          t_parent2.sizes[t_parent2.ndims - 1];

                Addli_Offset scratch_idx = addli__reserve_float(
                    &ctx->op_data,
                    ADDLI_MAX(p1_mat_size, p2_mat_size)
                );

                Addli_Float *scratch_buff = &ctx->op_data.items[scratch_idx];

                Addli_Dim_Size global_tensor_coord[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent1_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_USize parent2_strides[ADDLI_MAX_NUM_DIMS] = { 0 };
                Addli_Offset p1_linear_coord = 0;
                Addli_Offset p2_linear_coord = 0;

                addli__calc_strides(t_parent1.ndims,
                                    t_parent1.sizes,
                                    t_curr.ndims,
                                    parent1_strides);

                addli__calc_strides(t_parent2.ndims,
                                    t_parent2.sizes,
                                    t_curr.ndims,
                                    parent2_strides);


                for (Addli_Offset batch = 0; batch < num_batches; batch++) {
                    if (t_parent1.requires_grad) {
                        addli__compute_matmul_t_on_slice(t_curr.sizes[t_curr.ndims - 2],
                                                         t_curr.sizes[t_curr.ndims - 1],
                                                         t_parent2.sizes[t_parent2.ndims - 2],
                                                         t_parent2.sizes[t_parent2.ndims - 1],
                                                         &t_curr_grad[batch * result_mat_size],
                                                         &parent2_grads[p2_linear_coord],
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
                                                         &parent1_values[p1_linear_coord],
                                                         &t_curr_grad[batch * result_mat_size],
                                                         scratch_buff);

                        for (Addli_Offset temp = 0; temp < p2_mat_size; temp++) {
                            parent2_grads[p2_linear_coord + temp] += scratch_buff[temp];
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

                ctx->op_data.pos = scratch_idx;
            } break;

            default:
                ADDLI_PANIC("Unknown / unimplemented tensor type.");
                break;
        }
    }
}

void addli_print_graphviz(FILE* file, Addli_Context ctx) {
    ADDLI_PANIC("todo");
}

#endif
