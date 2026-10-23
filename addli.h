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
#   define ADDLI_CHECK_EXPR(...) __VA_ARGS__
#else
#   define ADDLI_CHECK_EXPR(...)
#endif

#define ADDLI_TENSOR_TYPE_LIST(X)                                              \
    X(ADDLI_TENSOR_PARAMETER)                                                  \
    X(ADDLI_TENSOR__UNARY_OP_START)                                            \
    X(ADDLI_TENSOR_RELU)                                                       \
    X(ADDLI_TENSOR_POW_INT)                                                    \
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
} Addli_Tensor_Type;
#undef X

#define X(op) #op,
static const char *ADDLI_TENSOR_TYPE_AS_STR[] = {
    ADDLI_TENSOR_TYPE_LIST(X)
};
#undef X

typedef uint32_t Addli_Offset;
typedef uint16_t Addli_Dim_Size;
typedef uint16_t Addli_Tensor_Index;
typedef uint8_t  Addli_Num_Dim_Int_Type;

#ifndef ADDLI_MAX_NUM_DIMS
#   define ADDLI_MAX_NUM_DIMS 8
#endif

// TODO: think about packing the Addli_Tensor_Type enum. Currently it is 4
//       bytes but we can get away with 2 which would make our struct a nice 32
//       bytes. So, on a 64 byte cache line we will get 2 full ones
typedef struct {
    Addli_Offset           value;
    Addli_Offset           grad;
    Addli_Dim_Size         dims[ADDLI_MAX_NUM_DIMS];
    Addli_Tensor_Index     parents[2];
    Addli_Tensor_Type      type;
    bool                   requires_grad;
    Addli_Num_Dim_Int_Type num_dims;
} Addli_Tensor;

#ifndef ADDLI_TENSOR_ARRAY_INIT_CAP
#   define ADDLI_TENSOR_ARRAY_INIT_CAP 128
#endif

typedef struct {
    Addli_Tensor       *items;
    Addli_Tensor_Index capacity;
    Addli_Tensor_Index pos;
} Addli_Tensor_Array;

#ifndef ADDLI_FLOAT_TYPE
#   define ADDLI_FLOAT_TYPE float
#endif

typedef ADDLI_FLOAT_TYPE Addli_Float;

#ifndef ADDLI_DATA_ARRAY_INIT_CAP
#   define ADDLI_DATA_ARRAY_INIT_CAP 512
#endif

typedef struct {
    Addli_Float  *items;
    Addli_Offset pos;
    Addli_Offset capacity;
} Addli_Data_Array;

typedef struct {
    Addli_Data_Array   param_data;
    Addli_Data_Array   op_data;
    Addli_Tensor_Array graph;
    Addli_Tensor_Index *topo_ordering;
    Addli_Tensor_Index num_ordered;
} Addli_Compute_Context;


Addli_Tensor_Index addli__push_tensor(Addli_Tensor_Array *arr,
                                      Addli_Tensor t);

Addli_Offset addli__reserve_data(Addli_Data_Array *arr,
                                 Addli_Offset num_items);

Addli_Tensor_Index addli__topo_sort(Addli_Tensor_Array *arr,
                                    Addli_Tensor_Index index,
                                    Addli_Tensor_Index result[arr->pos]);

bool addli__check_dims_compatible_elemwise(Addli_Num_Dim_Int_Type num_dim1,
                                           Addli_Dim_Size dim1[num_dim1],
                                           Addli_Num_Dim_Int_Type num_dim2,
                                           Addli_Dim_Size dim2[num_dim2]);

void addli__broacast_dim_elemwise(Addli_Num_Dim_Int_Type num_dim1,
                                  Addli_Dim_Size dim1[num_dim1],
                                  Addli_Num_Dim_Int_Type num_dim2,
                                  Addli_Dim_Size dim2[num_dim2],
                                  Addli_Dim_Size result[ADDLI_MAX_NUM_DIMS]);

void addli__calc_strides(Addli_Num_Dim_Int_Type num_dims,
                         Addli_Dim_Size dims[num_dims],
                         Addli_Num_Dim_Int_Type result_num_dims,
                         Addli_Offset result[result_num_dims]);

Addli_Tensor_Index addli_zeros(Addli_Compute_Context *ctx,
                               Addli_Num_Dim_Int_Type num_dims,
                               Addli_Dim_Size dims[num_dims],
                               bool req_grad);

Addli_Tensor_Index addli_ones(Addli_Compute_Context *ctx,
                              Addli_Num_Dim_Int_Type num_dims,
                              Addli_Dim_Size dims[num_dims],
                              bool req_grad);

Addli_Tensor_Index addli_add(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a,
                             Addli_Tensor_Index b);

Addli_Tensor_Index addli_sub(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a,
                             Addli_Tensor_Index b);

Addli_Tensor_Index addli_elem_mul(Addli_Compute_Context *ctx,
                                  Addli_Tensor_Index a,
                                  Addli_Tensor_Index b);

Addli_Tensor_Index addli_mat_mul(Addli_Compute_Context *ctx,
                                 Addli_Tensor_Index a,
                                 Addli_Tensor_Index b);

Addli_Tensor_Index addli_relu(Addli_Compute_Context *ctx,
                              Addli_Tensor_Index a);

Addli_Tensor_Index addli_pow_int(Addli_Compute_Context *ctx,
                                 Addli_Tensor_Index a,
                                 int16_t pow);

Addli_Tensor_Index addli_exp(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a);

void addli_print_graphviz(FILE* file, Addli_Compute_Context ctx);

void addli_set_param_value(Addli_Compute_Context *ctx,
                           Addli_Tensor_Index i,
                           Addli_Float *data);

void addli_compute_forward(Addli_Compute_Context *ctx, Addli_Tensor_Index index);
void addli_compute_backward(Addli_Compute_Context *ctx, Addli_Tensor_Index index);

#endif


#ifdef ADDLI_IMPLEMENTATION

Addli_Tensor_Index addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor t) {
    if (!arr->items || arr->capacity == 0) {
        arr->capacity = ADDLI_TENSOR_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Tensor*) ADDLI_CALLOC(arr->capacity, sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for tensor array.");
    }
    if (arr->pos == UINT16_MAX) {
        ADDLI_PANIC("Reached maximum number of tensors.");
    }
    if (arr->pos >= arr->capacity) {
        arr->capacity *= 2;
        arr->items = (Addli_Tensor*) ADDLI_REALLOC(arr->items,
                                                   arr->capacity * sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for tensor array.");
    }

    Addli_Tensor_Index pos = arr->pos++;
    arr->items[pos] = t;
    return pos;
}

Addli_Offset addli__reserve_data(Addli_Data_Array *arr, Addli_Offset num_items) {
    if (!arr->items || arr->capacity == 0) {
        arr->capacity = ADDLI_DATA_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Float*) ADDLI_CALLOC(arr->capacity, sizeof(Addli_Float));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for data array.");
    }
    if ((uint64_t)arr->pos + (uint64_t)num_items > UINT32_MAX) {
        ADDLI_PANIC("Reached maximum number of data elements.");
    }
    if (arr->pos + num_items >= arr->capacity) {
        arr->capacity *= 2;
        arr->items = (Addli_Float*) ADDLI_REALLOC(arr->items,
                                                  arr->capacity * sizeof(Addli_Float));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for data array.");
    }

    Addli_Offset pos = arr->pos;
    arr->pos += num_items;
    return pos;
}

Addli_Tensor_Index addli__topo_sort(Addli_Tensor_Array *arr,
                                    Addli_Tensor_Index index,
                                    Addli_Tensor_Index result[arr->pos]) {
    ADDLI_CHECK_EXPR(
        if (index >= arr->pos) ADDLI_PANIC("Index out of bounds for topo_sort.");
    );

    bool *visited = (bool*) ADDLI_CALLOC(arr->pos, sizeof(bool));
    if (!visited) ADDLI_PANIC("Couldn't allocate memory :(");
    for (Addli_Tensor_Index i = 0; i < arr->pos; i++) {
        visited[i] = false;
    }

    Addli_Tensor_Index stack_count = 0;
    Addli_Tensor_Index result_idx = 0;

    stack_count++;
    result[arr->pos - stack_count] = index;
    while (stack_count) {
        index = result[arr->pos - stack_count];

        if (visited[index]) {
            result[result_idx++] = index;
            stack_count--;
            continue;
        }
        visited[index] = true;

        if (arr->items[index].type == ADDLI_TENSOR_PARAMETER) {
            result[result_idx++] = index;
            stack_count--;
            continue;
        }

        if (!visited[arr->items[index].parents[0]]) {
            stack_count++;
            result[arr->pos - stack_count] = arr->items[index].parents[0];
        }

        if (ADDLI_TENSOR_HAS_SECOND_PARENT(arr->items[index].type)) {
            if (!visited[arr->items[index].parents[1]]) {
                stack_count++;
                result[arr->pos - stack_count] = arr->items[index].parents[1];
            }
        }
    }

    ADDLI_FREE(visited);
    return result_idx;
}

bool addli__check_dims_compatible_elemwise(Addli_Num_Dim_Int_Type num_dim1,
                                           Addli_Dim_Size dim1[num_dim1],
                                           Addli_Num_Dim_Int_Type num_dim2,
                                           Addli_Dim_Size dim2[num_dim2]) {
    for (Addli_Num_Dim_Int_Type i = 0; i < ADDLI_MIN(num_dim1, num_dim2); i++) {
        Addli_Num_Dim_Int_Type idx_1 = num_dim1 - i - 1;
        Addli_Num_Dim_Int_Type idx_2 = num_dim2 - i - 1;
        if (dim1[idx_1] != dim2[idx_2] && dim1[idx_1] != 1 && dim2[idx_2] != 1) {
            return false;
        }
    }
    return true;
}

void addli__broacast_dim_elemwise(Addli_Num_Dim_Int_Type num_dim1,
                                  Addli_Dim_Size dim1[num_dim1],
                                  Addli_Num_Dim_Int_Type num_dim2,
                                  Addli_Dim_Size dim2[num_dim2],
                                  Addli_Dim_Size result[ADDLI_MAX_NUM_DIMS]) {
    Addli_Num_Dim_Int_Type result_idx = ADDLI_MAX(num_dim1, num_dim2) - 1;

    while (num_dim1 != 0 && num_dim2 != 0) {
        result[result_idx--] = ADDLI_MAX(dim1[num_dim1 - 1], dim2[num_dim2 - 1]);
        num_dim1--;
        num_dim2--;
    }

    while (num_dim1 != 0) {
        result[result_idx--] = dim1[num_dim1 - 1];
        num_dim1--;
    }

    while (num_dim2 != 0) {
        result[result_idx--] = dim2[num_dim2 - 1];
        num_dim2--;
    }
}

bool addli__check_dims_compatible_matmul(Addli_Num_Dim_Int_Type num_dim1,
                                         Addli_Dim_Size dim1[num_dim1],
                                         Addli_Num_Dim_Int_Type num_dim2,
                                         Addli_Dim_Size dim2[num_dim2]) {
    ADDLI_CHECK_EXPR(
        if (num_dim1 < 2 || num_dim1 < 2)
            ADDLI_PANIC("Can't do matmul with tensor dimension less than 2");
    );

    if (dim1[num_dim1 - 1] != dim2[num_dim2 - 2]) return false;

    return addli__check_dims_compatible_elemwise(num_dim1 - 2,
                                                 dim1,
                                                 num_dim2 - 2,
                                                 dim2);

}


void addli__broacast_dim_matmul(Addli_Num_Dim_Int_Type num_dim1,
                                Addli_Dim_Size dim1[num_dim1],
                                Addli_Num_Dim_Int_Type num_dim2,
                                Addli_Dim_Size dim2[num_dim2],
                                Addli_Dim_Size result[ADDLI_MAX_NUM_DIMS]) {
    ADDLI_CHECK_EXPR(
        if (num_dim1 < 2 || num_dim1 < 2)
            ADDLI_PANIC("Can't do matmul with tensor dimension less than 2");
    );

    addli__broacast_dim_elemwise(num_dim1 - 2,
                                 dim1,
                                 num_dim2 - 2,
                                 dim2,
                                 result);

    result[ADDLI_MAX(num_dim1, num_dim2) - 2] = dim1[num_dim1 - 2];
    result[ADDLI_MAX(num_dim1, num_dim2) - 1] = dim2[num_dim2 - 1];
}

Addli_Tensor_Index addli_zeros(Addli_Compute_Context *ctx,
                               Addli_Num_Dim_Int_Type num_dims,
                               Addli_Dim_Size dims[num_dims],
                               bool req_grad) {
    ADDLI_CHECK_EXPR(
        if (num_dims > ADDLI_MAX_NUM_DIMS)
            ADDLI_PANIC("Can't exceed maximum number of dimensions allowed " ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    );

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { 0, 0 },
        .type = ADDLI_TENSOR_PARAMETER,
        .requires_grad = req_grad,
        .num_dims = num_dims
    };

    Addli_Offset num_items = 1;

    for (Addli_Num_Dim_Int_Type i = 0; i < num_dims; i++) {
        ADDLI_CHECK_EXPR(
            if (dims[i] == 0)
                ADDLI_PANIC("A dimension of size 0 isn't allowed.");
        );
        t.dims[i] = dims[i];
        num_items *= dims[i];
    }

    Addli_Tensor_Index idx = addli__push_tensor(&ctx->graph, t);

    Addli_Offset val_start = addli__reserve_data(&ctx->param_data, num_items);
    for (Addli_Offset i = 0; i < num_items; i++) {
        ctx->param_data.items[val_start + i] = 0.0f;
    }

    ctx->graph.items[idx].value = val_start;

    if (req_grad) {
        Addli_Offset grad_start = addli__reserve_data(&ctx->param_data, num_items);
        for (Addli_Offset i = 0; i < num_items; i++) {
            ctx->param_data.items[grad_start + i] = 0.0f;
        }
        ctx->graph.items[idx].grad = grad_start;
    }

    return idx;
}

Addli_Tensor_Index addli_ones(Addli_Compute_Context *ctx,
                              Addli_Num_Dim_Int_Type num_dims,
                              Addli_Dim_Size dims[num_dims],
                              bool req_grad) {
    ADDLI_CHECK_EXPR(
        if (num_dims > ADDLI_MAX_NUM_DIMS)
            ADDLI_PANIC("Can't exceed maximum number of dimensions allowed " ADDLI_STR(ADDLI_MAX_NUM_DIMS));
    );

    Addli_Tensor t = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { 0, 0 },
        .type = ADDLI_TENSOR_PARAMETER,
        .requires_grad = req_grad,
        .num_dims = num_dims
    };

    Addli_Offset num_items = 1;

    for (Addli_Num_Dim_Int_Type i = 0; i < num_dims; i++) {
        ADDLI_CHECK_EXPR(
            if (dims[i] == 0)
                ADDLI_PANIC("A dimension of size 0 isn't allowed.");
        );
        t.dims[i] = dims[i];
        num_items *= dims[i];
    }

    Addli_Tensor_Index idx = addli__push_tensor(&ctx->graph, t);

    Addli_Offset val_start = addli__reserve_data(&ctx->param_data, num_items);
    for (Addli_Offset i = 0; i < num_items; i++) {
        ctx->param_data.items[val_start + i] = 1.0f;
    }

    ctx->graph.items[idx].value = val_start;

    if (req_grad) {
        Addli_Offset grad_start = addli__reserve_data(&ctx->param_data, num_items);
        for (Addli_Offset i = 0; i < num_items; i++) {
            ctx->param_data.items[grad_start + i] = 0.0f;
        }
        ctx->graph.items[idx].grad = grad_start;
    }

    return idx;
}

Addli_Tensor_Index addli_add(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a,
                             Addli_Tensor_Index b) {
    Addli_Tensor tensor_a = ctx->graph.items[a];
    Addli_Tensor tensor_b = ctx->graph.items[b];

    if (!addli__check_dims_compatible_elemwise(tensor_a.num_dims,
                                               tensor_a.dims,
                                               tensor_b.num_dims,
                                               tensor_b.dims)) {
        ADDLI_PANIC("Incompatible dimension sizes for addli_add.");
    }

    Addli_Tensor a_plus_b = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_ADD,
        .requires_grad = tensor_a.requires_grad || tensor_b.requires_grad,
        .num_dims = ADDLI_MAX(tensor_a.num_dims, tensor_b.num_dims)
    };

    addli__broacast_dim_elemwise(tensor_a.num_dims,
                                 tensor_a.dims,
                                 tensor_b.num_dims,
                                 tensor_b.dims,
                                 a_plus_b.dims);

    return addli__push_tensor(&ctx->graph, a_plus_b);
}

Addli_Tensor_Index addli_sub(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a,
                             Addli_Tensor_Index b) {
    Addli_Tensor tensor_a = ctx->graph.items[a];
    Addli_Tensor tensor_b = ctx->graph.items[b];

    if (!addli__check_dims_compatible_elemwise(tensor_a.num_dims,
                                               tensor_a.dims,
                                               tensor_b.num_dims,
                                               tensor_b.dims)) {
        ADDLI_PANIC("Incompatible dimension sizes for addli_sub.");
    }

    Addli_Tensor a_minus_b = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_SUB,
        .requires_grad = tensor_a.requires_grad || tensor_b.requires_grad,
        .num_dims = ADDLI_MAX(tensor_a.num_dims, tensor_b.num_dims)
    };

    addli__broacast_dim_elemwise(tensor_a.num_dims,
                                 tensor_a.dims,
                                 tensor_b.num_dims,
                                 tensor_b.dims,
                                 a_minus_b.dims);

    return addli__push_tensor(&ctx->graph, a_minus_b);
}

Addli_Tensor_Index addli_elem_mul(Addli_Compute_Context *ctx,
                                  Addli_Tensor_Index a,
                                  Addli_Tensor_Index b) {
    Addli_Tensor tensor_a = ctx->graph.items[a];
    Addli_Tensor tensor_b = ctx->graph.items[b];

    if (!addli__check_dims_compatible_elemwise(tensor_a.num_dims,
                                               tensor_a.dims,
                                               tensor_b.num_dims,
                                               tensor_b.dims)) {
        ADDLI_PANIC("Incompatible dimension sizes for addli_elem_mul.");
    }

    Addli_Tensor a_elem_mul_b = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_ELEM_MUL,
        .requires_grad = tensor_a.requires_grad || tensor_b.requires_grad,
        .num_dims = ADDLI_MAX(tensor_a.num_dims, tensor_b.num_dims)
    };

    addli__broacast_dim_elemwise(tensor_a.num_dims,
                                 tensor_a.dims,
                                 tensor_b.num_dims,
                                 tensor_b.dims,
                                 a_elem_mul_b.dims);

    return addli__push_tensor(&ctx->graph, a_elem_mul_b);
}

Addli_Tensor_Index addli_mat_mul(Addli_Compute_Context *ctx,
                                 Addli_Tensor_Index a,
                                 Addli_Tensor_Index b) {
    Addli_Tensor tensor_a = ctx->graph.items[a];
    Addli_Tensor tensor_b = ctx->graph.items[b];

    if (!addli__check_dims_compatible_matmul(tensor_a.num_dims,
                                             tensor_a.dims,
                                             tensor_b.num_dims,
                                             tensor_b.dims)) {
        ADDLI_PANIC("Incompatible dimension sizes for addli_mat_mul.");
    }

    Addli_Tensor a_mat_mul_b = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .dims = { 0 },
        .parents = { a, b },
        .type = ADDLI_TENSOR_MAT_MUL,
        .requires_grad = tensor_a.requires_grad || tensor_b.requires_grad,
        .num_dims = ADDLI_MAX(tensor_a.num_dims, tensor_b.num_dims)
    };

    addli__broacast_dim_matmul(tensor_a.num_dims,
                               tensor_a.dims,
                               tensor_b.num_dims,
                               tensor_b.dims,
                               a_mat_mul_b.dims);

    return addli__push_tensor(&ctx->graph, a_mat_mul_b);
}

Addli_Tensor_Index addli_relu(Addli_Compute_Context *ctx,
                              Addli_Tensor_Index a) {
    Addli_Tensor relu = ctx->graph.items[a];
    relu.type = ADDLI_TENSOR_RELU;
    relu.parents[0] = a;
    relu.parents[1] = 0;

    return addli__push_tensor(&ctx->graph, relu);
}

Addli_Tensor_Index addli_pow_int(Addli_Compute_Context *ctx,
                                 Addli_Tensor_Index a,
                                 int16_t pow) {
    Addli_Tensor pow_int = ctx->graph.items[a];
    pow_int.type = ADDLI_TENSOR_POW_INT;
    pow_int.parents[0] = a;
    pow_int.parents[1] = (Addli_Tensor_Index) pow;

    return addli__push_tensor(&ctx->graph, pow_int);
}

Addli_Tensor_Index addli_exp(Addli_Compute_Context *ctx,
                             Addli_Tensor_Index a) {
    Addli_Tensor exp = ctx->graph.items[a];
    exp.type = ADDLI_TENSOR_EXP;
    exp.parents[0] = a;
    exp.parents[1] = 0;

    return addli__push_tensor(&ctx->graph, exp);
}

void addli_print_graphviz(FILE* file, Addli_Compute_Context ctx) {

    Addli_Tensor_Index *topo_ordering = (Addli_Tensor_Index*) ADDLI_CALLOC(ctx.graph.pos,
                                                                           sizeof(Addli_Tensor_Index));
    Addli_Tensor_Index n = addli__topo_sort(&ctx.graph, ctx.graph.pos - 1, topo_ordering);

    fprintf(file, "digraph addli_graph {\n");
    for (Addli_Tensor_Index i = 0; i < n; i++) {
        Addli_Tensor t = ctx.graph.items[topo_ordering[i]];
        switch (t.type) {
            case ADDLI_TENSOR_PARAMETER: {
                fprintf(file,
                        "  Node_%d[label=\"#%d:Parameter",
                        topo_ordering[i],
                        topo_ordering[i]);
                fprintf(file, "<");
                for (Addli_Num_Dim_Int_Type i = 0; i < t.num_dims; i++) {
                    fprintf(file, "%d", t.dims[i]);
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

    for (Addli_Tensor_Index i = 0; i < n; i++) {
        Addli_Tensor_Index reversed = n - i - 1;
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

void addli_set_param_value(Addli_Compute_Context *ctx,
                           Addli_Tensor_Index i,
                           Addli_Float *data) {
    ADDLI_CHECK_EXPR(
        if (i >= ctx->graph.pos) ADDLI_PANIC("Out of bounds index for param.");
    );

    Addli_Tensor t = ctx->graph.items[i];

    ADDLI_CHECK_EXPR(
        if (t.type != ADDLI_TENSOR_PARAMETER)
            ADDLI_PANIC("Cannot set non parameter type tensor's data.");
    );

    Addli_Offset num_items = 1;
    for (Addli_Num_Dim_Int_Type n = 0; n < t.num_dims; n++) {
        num_items *= t.dims[n];
    }

    for (Addli_Offset i = 0; i < num_items; i++) {
        ctx->param_data.items[t.value + i] = data[i];
    }
}

inline void addli__calc_strides(Addli_Num_Dim_Int_Type num_dims,
                                Addli_Dim_Size dims[num_dims],
                                Addli_Num_Dim_Int_Type result_num_dims,
                                Addli_Offset result[result_num_dims]) {
    Addli_Offset stride = 1;
    while (num_dims) {
        result[result_num_dims - 1] = dims[num_dims - 1] == 1? 0 : stride;
        stride *= dims[num_dims - 1];
        num_dims--;
        result_num_dims--;
    }
    while (result_num_dims) {
        result[result_num_dims - 1] = 0;
        result_num_dims--;
    }
}

// TODO: this is naive implementation and possibly wrong come back and redo this and
//       make sure it's as performant as we can make it while staying machine agnostic
void addli__perform_matmul(Addli_Offset m,
                           Addli_Offset n,
                           Addli_Offset k,
                           Addli_Float *m1,
                           Addli_Float *m2,
                           Addli_Float *out) {
    for (uint64_t i = 0; i < m * k; i++) { 
        out[i] = 0.0f;
    }

    for (Addli_Offset row_m1 = 0; row_m1 < m; row_m1++) {
        for (Addli_Offset col_m1 = 0; col_m1 < n; col_m1++) {
            for (Addli_Offset col_m2 = 0; col_m2 < k; col_m2++) {
                out[row_m1 * k + col_m2] += m1[row_m1 * n + col_m1] * m2[col_m1 * k + col_m2];
            }
        }
    }

}

// TODO: assume compute graph doesn't change most of the time and so save a
//       'tape' of the work done so that next time this is called we can skip
//       the setups and switch case checking and go straight to the calculation part
void addli_compute_forward(Addli_Compute_Context *ctx, Addli_Tensor_Index index) {
    ADDLI_CHECK_EXPR(
        if (index >= ctx->graph.pos)
            ADDLI_PANIC("Index out of bounds for compute forward.");
    );

    if (index >= ctx->num_ordered) {
        if (!ctx->topo_ordering) {
            ctx->topo_ordering = ADDLI_CALLOC(ctx->graph.pos,
                                              sizeof(Addli_Tensor_Index));
        }
        else {
            ctx->topo_ordering = ADDLI_REALLOC(ctx->topo_ordering,
                                               ctx->graph.pos * sizeof(Addli_Tensor_Index));
        }
        ctx->num_ordered = addli__topo_sort(&ctx->graph, index, ctx->topo_ordering);
    }

    ctx->op_data.pos = 0;

    for (Addli_Offset i = 0; i < ctx->num_ordered; i++) {
        Addli_Tensor curr_tensor = ctx->graph.items[ctx->topo_ordering[i]];
        if (curr_tensor.type == ADDLI_TENSOR_PARAMETER) continue;

        Addli_Offset num_values = 1;
        for (Addli_Num_Dim_Int_Type n = 0; n < curr_tensor.num_dims; n++) {
            num_values *= curr_tensor.dims[n];
        }

        curr_tensor.value = addli__reserve_data(&ctx->op_data, num_values);
        if (curr_tensor.requires_grad) {
            curr_tensor.grad = addli__reserve_data(&ctx->op_data, num_values);
        }
        ctx->graph.items[ctx->topo_ordering[i]].value = curr_tensor.value;
        ctx->graph.items[ctx->topo_ordering[i]].grad = curr_tensor.grad;

        switch (curr_tensor.type) {
            case ADDLI_TENSOR_PARAMETER: {} break;
            case ADDLI_TENSOR_RELU: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Float *p1_data_base = (p1.type == ADDLI_TENSOR_PARAMETER) ?
                                            &ctx->param_data.items[p1.value] :
                                            &ctx->op_data.items[p1.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    ctx->op_data.items[curr_tensor.value + i] = ADDLI_MAX(p1_data_base[i], 0);
                }
            } break;
            case ADDLI_TENSOR_POW_INT: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];

                Addli_Float *p1_data_base = (p1.type == ADDLI_TENSOR_PARAMETER) ?
                                            &ctx->param_data.items[p1.value] :
                                            &ctx->op_data.items[p1.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    int16_t power = (int16_t) curr_tensor.parents[1];
                    Addli_Float base = p1_data_base[i];
                    Addli_Float result = 1.0f;

                    if (power < 0) {
                        base = (1 / base);
                        power = -power;
                    }


                    while (power > 0) {
                        if (power & 1) result *= base;

                        base *= base;
                        power >>= 1;
                    }

                    ctx->op_data.items[curr_tensor.value + i] = result;
                }
            } break;
            case ADDLI_TENSOR_EXP: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Float *p1_data_base = (p1.type == ADDLI_TENSOR_PARAMETER) ?
                                            &ctx->param_data.items[p1.value] :
                                            &ctx->op_data.items[p1.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    ctx->op_data.items[curr_tensor.value + i] = expf(p1_data_base[i]);
                }
            } break;
            case ADDLI_TENSOR_ADD: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Tensor p2 = ctx->graph.items[curr_tensor.parents[1]];

                Addli_Offset p1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset p2_strides[ADDLI_MAX_NUM_DIMS] = {0};

                addli__calc_strides(p1.num_dims,
                                    p1.dims,
                                    curr_tensor.num_dims,
                                    p1_strides);

                addli__calc_strides(p2.num_dims,
                                    p2.dims,
                                    curr_tensor.num_dims,
                                    p2_strides);

                Addli_Float *p1_data_base = p1.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p1.value]:
                                                  &ctx->op_data.items[p1.value];
                Addli_Float *p2_data_base = p2.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p2.value]:
                                                  &ctx->op_data.items[p2.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    Addli_Offset p1_offset = 0;
                    Addli_Offset p2_offset = 0;
                    Addli_Offset remainder = i;

                    for (Addli_Num_Dim_Int_Type d = curr_tensor.num_dims; d > 0; d--) {
                        p1_offset += (remainder % curr_tensor.dims[d - 1]) * p1_strides[d - 1];
                        p2_offset += (remainder % curr_tensor.dims[d - 1]) * p2_strides[d - 1];

                        remainder /= curr_tensor.dims[d - 1];
                    }

                    ctx->op_data.items[curr_tensor.value + i] =
                        p1_data_base[p1_offset] + p2_data_base[p2_offset];
                }
            } break;
            case ADDLI_TENSOR_SUB: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Tensor p2 = ctx->graph.items[curr_tensor.parents[1]];

                Addli_Offset p1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset p2_strides[ADDLI_MAX_NUM_DIMS] = {0};

                addli__calc_strides(p1.num_dims,
                                    p1.dims,
                                    curr_tensor.num_dims,
                                    p1_strides);

                addli__calc_strides(p2.num_dims,
                                    p2.dims,
                                    curr_tensor.num_dims,
                                    p2_strides);

                Addli_Float *p1_data_base = p1.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p1.value]:
                                                  &ctx->op_data.items[p1.value];
                Addli_Float *p2_data_base = p2.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p2.value]:
                                                  &ctx->op_data.items[p2.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    Addli_Offset p1_offset = 0;
                    Addli_Offset p2_offset = 0;
                    Addli_Offset remainder = i;

                    for (Addli_Num_Dim_Int_Type d = curr_tensor.num_dims; d > 0; d--) {
                        p1_offset += (remainder % curr_tensor.dims[d - 1]) * p1_strides[d - 1];
                        p2_offset += (remainder % curr_tensor.dims[d - 1]) * p2_strides[d - 1];

                        remainder /= curr_tensor.dims[d - 1];
                    }

                    ctx->op_data.items[curr_tensor.value + i] =
                        p1_data_base[p1_offset] - p2_data_base[p2_offset];
                }
            } break;
            case ADDLI_TENSOR_ELEM_MUL: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Tensor p2 = ctx->graph.items[curr_tensor.parents[1]];

                Addli_Offset p1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset p2_strides[ADDLI_MAX_NUM_DIMS] = {0};

                addli__calc_strides(p1.num_dims,
                                    p1.dims,
                                    curr_tensor.num_dims,
                                    p1_strides);

                addli__calc_strides(p2.num_dims,
                                    p2.dims,
                                    curr_tensor.num_dims,
                                    p2_strides);

                Addli_Float *p1_data_base = p1.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p1.value]:
                                                  &ctx->op_data.items[p1.value];
                Addli_Float *p2_data_base = p2.type == ADDLI_TENSOR_PARAMETER?
                                                  &ctx->param_data.items[p2.value]:
                                                  &ctx->op_data.items[p2.value];

                for (Addli_Offset i = 0; i < num_values; i++) {
                    Addli_Offset p1_offset = 0;
                    Addli_Offset p2_offset = 0;
                    Addli_Offset remainder = i;

                    for (Addli_Num_Dim_Int_Type d = curr_tensor.num_dims; d > 0; d--) {
                        p1_offset += (remainder % curr_tensor.dims[d - 1]) * p1_strides[d - 1];
                        p2_offset += (remainder % curr_tensor.dims[d - 1]) * p2_strides[d - 1];

                        remainder /= curr_tensor.dims[d - 1];
                    }

                    ctx->op_data.items[curr_tensor.value + i] =
                        p1_data_base[p1_offset] * p2_data_base[p2_offset];
                }
            } break;
            case ADDLI_TENSOR_MAT_MUL: {
                Addli_Tensor p1 = ctx->graph.items[curr_tensor.parents[0]];
                Addli_Tensor p2 = ctx->graph.items[curr_tensor.parents[1]];

                Addli_Offset p1_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset p2_strides[ADDLI_MAX_NUM_DIMS] = {0};
                Addli_Offset output_strides[ADDLI_MAX_NUM_DIMS] = {0};

                addli__calc_strides(p1.num_dims,
                                    p1.dims,
                                    curr_tensor.num_dims,
                                    p1_strides);

                addli__calc_strides(p2.num_dims,
                                    p2.dims,
                                    curr_tensor.num_dims,
                                    p2_strides);

                addli__calc_strides(curr_tensor.num_dims,
                                    curr_tensor.dims,
                                    curr_tensor.num_dims,
                                    output_strides);

                Addli_Offset num_batches = 1;

                for (Addli_Num_Dim_Int_Type d = 0; d < curr_tensor.num_dims - 2; d++) {
                    num_batches *= curr_tensor.dims[d];
                }

                Addli_Float *p1_data_base = (p1.type == ADDLI_TENSOR_PARAMETER) ?
                                            &ctx->param_data.items[p1.value] :
                                            &ctx->op_data.items[p1.value];

                Addli_Float *p2_data_base = (p2.type == ADDLI_TENSOR_PARAMETER) ?
                                            &ctx->param_data.items[p2.value] :
                                            &ctx->op_data.items[p2.value];

                Addli_Float *curr_tensor_data_base = &ctx->op_data.items[curr_tensor.value];

                for (Addli_Offset i = 0; i < num_batches; i++) {
                    Addli_Offset p1_offset = 0;
                    Addli_Offset p2_offset = 0;
                    Addli_Offset output_offset = 0;
                    Addli_Offset remainder = i;

                    for (Addli_Num_Dim_Int_Type d = curr_tensor.num_dims - 2; d > 0; d--) {
                        p1_offset += (remainder % curr_tensor.dims[d - 1]) * p1_strides[d - 1];
                        p2_offset += (remainder % curr_tensor.dims[d - 1]) * p2_strides[d - 1];
                        output_offset += (remainder % curr_tensor.dims[d - 1]) * output_strides[d - 1];

                        remainder /= curr_tensor.dims[d - 1];
                    }

                    addli__perform_matmul(p1.dims[p1.num_dims - 2],
                                          p1.dims[p1.num_dims - 1],
                                          p2.dims[p2.num_dims - 1],
                                          &p1_data_base[p1_offset],
                                          &p2_data_base[p2_offset],
                                          &curr_tensor_data_base[output_offset]);
                }
            } break;
            default: {
                ADDLI_PANIC("Unknown or unimplemented tensor operation type.");
            } break;
        }
    }
}

void addli_compute_backward(Addli_Compute_Context *ctx, Addli_Tensor_Index index) {
    ADDLI_PANIC("Unimplemented");
}

#endif
