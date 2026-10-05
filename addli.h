#ifndef ADDLI_H
#define ADDLI_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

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


typedef uint32_t Addli_Offset;
typedef uint16_t Addli_Dim_Size;

#ifndef ADDLI_MAX_NUM_DIMS
#   define ADDLI_MAX_NUM_DIMS 8
#endif

typedef struct {
    Addli_Offset   num_items;
    Addli_Dim_Size dim_sizes[ADDLI_MAX_NUM_DIMS];
    uint8_t        num_dims;
} Addli_NDArray_Header;

#define ADDLI_NODE_TYPE_LIST(X)                                                \
    X(ADDLI_NODE_PARAMETER)                                                    \
    X(ADDLI_NODE__UNARY_OP_START)                                              \
    X(ADDLI_NODE_RELU)                                                         \
    X(ADDLI_NODE_POW_INT)                                                      \
    X(ADDLI_NODE_EXP)                                                          \
    X(ADDLI_NODE__BINARY_OP_START)                                             \
    X(ADDLI_NODE_ADD)                                                          \
    X(ADDLI_NODE_SUB)                                                          \
    X(ADDLI_NODE_ELEM_MUL)                                                     \
    X(ADDLI_NODE_MAT_MUL)                                                      

#define ADDLI_NODE_HAS_SECOND_PARENT(type) (type) > ADDLI_NODE__BINARY_OP_START

#define X(op) op,
typedef enum {
    ADDLI_NODE_TYPE_LIST(X)
} Addli_Tensor_Type;
#undef X

#define X(op) #op,
static const char *ADDLI_NODE_TYPE_AS_STR[] = {
    ADDLI_NODE_TYPE_LIST(X)
};
#undef X

typedef uint16_t Addli_Tensor_Offset;

// TODO: might not even have to store the value and graph indicies. Just assume
//       the data will be layed out in memory in the topo_ordering of the nodes
//       with the first dim_sizes[...] many belonging to the first param, so
//       on...
typedef struct {
    Addli_NDArray_Header dim_header;
    Addli_Offset         value;
    Addli_Offset         grad;
    Addli_Tensor_Offset    parents[2];
    Addli_Tensor_Type      type;
    bool                 requires_grad;
} Addli_Tensor;

#define ADDLI_NODE_ARRAY_INIT_CAP 128

typedef struct {
    Addli_Tensor        *items;
    Addli_Offset      capacity;
    Addli_Tensor_Offset pos;
} Addli_Tensor_Array;

#ifndef ADDLI_FLOAT_TYPE
#   define ADDLI_FLOAT_TYPE float
#endif

typedef ADDLI_FLOAT_TYPE Addli_Float;

typedef struct {
    Addli_Float  *items;
    Addli_Offset pos;
    Addli_Offset capacity;
} Addli_Data_Array;

typedef struct {
    Addli_Tensor_Array  graph;
    Addli_Data_Array param_data;
    Addli_Data_Array op_data;
    Addli_Tensor_Offset *topo_ordering;
    Addli_Tensor_Offset num_ordered;
} Addli_Compute_Context;

#define ADDLI_GET_TENSOR(ctx, idx) (ctx).graph.items[(idx)]

Addli_Tensor_Offset addli_zeros(Addli_Compute_Context *ctx,
                                              uint8_t num_dims,
                                              Addli_Dim_Size dims[num_dims]);

Addli_Tensor_Offset addli_ones(Addli_Compute_Context *ctx,
                                             uint8_t num_dims,
                                             Addli_Dim_Size dims[num_dims]);

Addli_Tensor_Offset addli_add(Addli_Compute_Context *ctx,
                                     Addli_Tensor_Offset a,
                                     Addli_Tensor_Offset b);

Addli_Tensor_Offset addli_sub(Addli_Compute_Context *ctx,
                                     Addli_Tensor_Offset a,
                                     Addli_Tensor_Offset b);

Addli_Tensor_Offset addli_elem_mul(Addli_Compute_Context *ctx,
                                          Addli_Tensor_Offset a,
                                          Addli_Tensor_Offset b);

Addli_Tensor_Offset addli_mat_mul(Addli_Compute_Context *ctx,
                                          Addli_Tensor_Offset a,
                                          Addli_Tensor_Offset b);

Addli_Tensor_Offset addli_relu(Addli_Compute_Context *ctx, Addli_Tensor_Offset a);

Addli_Tensor_Offset addli_pow_int(Addli_Compute_Context *ctx, Addli_Tensor_Offset a, uint16_t pow);

Addli_Tensor_Offset addli_exp(Addli_Compute_Context *ctx, Addli_Tensor_Offset a);

Addli_Offset addli__alloc_float(Addli_Data_Array *arr, Addli_Offset num_items);

Addli_Tensor_Offset addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor n);
Addli_Tensor_Offset addli_topo_sort(Addli_Tensor_Array *arr,
                                    Addli_Tensor_Offset index,
                                    Addli_Tensor_Offset result[arr->pos]);

void addli_set_param_value(Addli_Compute_Context *ctx, Addli_Tensor_Offset i, Addli_Float *data);

void addli_compute_forward(Addli_Compute_Context *ctx);
void addli_compute_backward(Addli_Compute_Context *ctx);

#endif


#ifdef ADDLI_IMPLEMENTATION

Addli_Tensor_Offset addli__push_tensor(Addli_Tensor_Array *arr, Addli_Tensor n) {
    if (!arr->items || arr->capacity == 0) {
        arr->capacity = ADDLI_NODE_ARRAY_INIT_CAP;
        arr->pos = 0;
        arr->items = (Addli_Tensor*) ADDLI_CALLOC(arr->capacity, sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for node array.");
    }
    if (arr->pos == UINT16_MAX) {
        ADDLI_PANIC("Reached maximum number of nodes.");
    }
    if (arr->pos >= arr->capacity) {
        arr->capacity *= 2;
        arr->items = (Addli_Tensor*) ADDLI_REALLOC(arr->items,
                                                 arr->capacity * sizeof(Addli_Tensor));
        if(!arr->items) ADDLI_PANIC("Could not allocate memory for node array.");
    }

    Addli_Tensor_Offset pos = arr->pos++;
    arr->items[pos] = n;
    return pos;
}

Addli_Tensor_Offset addli_topo_sort(Addli_Tensor_Array *arr,
                                 Addli_Tensor_Offset index,
                                 Addli_Tensor_Offset result[arr->pos]) {
    ADDLI_CHECK_EXPR(
        if (index >= arr->pos) ADDLI_PANIC("Index out of bounds.");
    );

    bool *visited = (bool*) ADDLI_CALLOC(arr->pos, sizeof(bool));
    if (!visited) ADDLI_PANIC("Couldn't allocate memory :(");
    for (Addli_Tensor_Offset i = 0; i < arr->pos; i++) {
        visited[i] = false;
    }

    // TODO: use the result array as the stack - we already assume that result
    // array will have enough capacity to hold arr->pos many items. So, we can
    // start the stack at result[arr->pos - 1] and grow downwards. So, split
    // result into a commited part and a stack part
    Addli_Tensor_Offset *stack = (Addli_Tensor_Offset*) ADDLI_CALLOC(arr->pos, sizeof(*stack));
    if (!stack) ADDLI_PANIC("Couldn't allocate memory :(");
    Addli_Tensor_Offset stack_count = 0;
    Addli_Tensor_Offset result_idx = 0;

    stack[stack_count++] = index;
    while (stack_count) {
        index = stack[stack_count-1];

        if (visited[index]) {
            result[result_idx++] = index;
            stack_count--;
            continue;
        }
        visited[index] = true;

        if (arr->items[index].type == ADDLI_NODE_PARAMETER) {
            result[result_idx++] = index;
            stack_count--;
            continue;
        }

        if (!visited[arr->items[index].parents[0]]) {
            stack[stack_count++] = arr->items[index].parents[0];
        }

        if (ADDLI_NODE_HAS_SECOND_PARENT(arr->items[index].type)) {
            if (!visited[arr->items[index].parents[0]]) {
                stack[stack_count++] = arr->items[index].parents[1];
            }
        }
    }

    ADDLI_FREE(stack);
    ADDLI_FREE(visited);
    return result_idx;
}

void addli_compute_forward(Addli_Compute_Context *ctx) {
    ADDLI_CHECK_EXPR(
        if (!ctx->topo_ordering)
            ADDLI_PANIC("Need to have topo ordering set before computing forward.");
    );

    ctx->op_data.pos = 0;


}

#endif

