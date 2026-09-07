#ifndef ADDLI_H
#define ADDLI_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>


#define ADDLI_XSTR(a) ADDLI_STR(a)
#define ADDLI_STR(a) #a

#define ADDLI_PANIC(str)                                                       \
    do {                                                                       \
        fprintf(stderr,                                                        \
                "[PANIC] "                                                     \
                ADDLI_XSTR(__FILE__) ":" ADDLI_XSTR(__LINE__) " "              \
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

#ifdef ADDLI_DEBUG
#   define ADDLI_DEBUG_EXPR(expr) expr
#else
#   define ADDLI_DEBUG_EXPR(expr)
#endif


typedef uint32_t ADDLI_Index;
typedef uint32_t ADDLI_UInt;

#ifndef ADDLI_FLOAT_T
#   define ADDLI_FLOAT_T float
#endif

typedef enum {
    ADDLI_OP_NONE,
    ADDLI_OP_ADD,
    ADDLI_OP_MUL,
    ADDLI_OP_RELU,
    ADDLI_OP_MSE,
} ADDLI_Op;

static const char *ADDLI_OP_TO_STR[] = {
    "OP_NONE",
    "OP_ADD",
    "OP_MUL",
    "OP_RELU",
    "OP_MSE",
};

typedef struct {
    ADDLI_Index   parents[2];
    ADDLI_UInt    nrows;
    ADDLI_UInt    ncols;
    ADDLI_FLOAT_T *values;
    ADDLI_FLOAT_T *grads;
    bool          requires_grad;
    ADDLI_Op      op;
} ADDLI_Node;

#define ADDLI_COMPUTE_GRAPH_INIT_CAP 64

typedef struct {
    ADDLI_UInt    capacity;
    ADDLI_Index   pos;
    ADDLI_Node    *graph;
    ADDLI_FLOAT_T *data;
    ADDLI_FLOAT_T *scratch;
} ADDLI_Context;

/**
 * Generic method for pushing a node `n` onto the computation graph.
 * Grows `ADDLI_Node*` dynamic array as necessary. Will initialize the dynamic
 * array if capacity is 0.
 *
 * The first element of the dynamic array is treated as a NULL node, i.e.
 * `ctx.graph[0]` is zeroed out and should be treated as NULL.
 *
 * Returns the index where the node was added.
 */
ADDLI_Index ADDLI_Context__push(ADDLI_Context *ctx,
                                ADDLI_Node    n);

/**
 * Push a node of op type ADDLI_OP_NONE into the computational graph.
 */
ADDLI_Index ADDLI_Context__push_none(ADDLI_Context *ctx,
                                     ADDLI_UInt    nrows,
                                     ADDLI_UInt    ncols,
                                     bool          requires_grad);

/**
 * Push a node of op type ADDLI_OP_ADD representing node(`a`) + node(`b`).
 */
ADDLI_Index ADDLI_Context__push_add(ADDLI_Context *ctx,
                                    ADDLI_Index   a,
                                    ADDLI_Index   b);

/**
 * Push a node of op type ADDLI_OP_MUL representing node(`a`) x node(`b`).
 */
ADDLI_Index ADDLI_Context__push_mul(ADDLI_Context *ctx,
                                    ADDLI_Index   a,
                                    ADDLI_Index   b);

/**
 * Push a node of op type ADDLI_OP_RELU representing ReLU(node(`i`)).
 */
ADDLI_Index ADDLI_Context__push_relu(ADDLI_Context *ctx,
                                     ADDLI_Index   i);

/**
 * Push a node of op type ADDLI_OP_MSE representing MSE(node(`a`), node(`b`)).
 */
ADDLI_Index ADDLI_Context__push_mse(ADDLI_Context *ctx,
                                    ADDLI_Index   a,
                                    ADDLI_Index   b);

/**
 * Performs a depth first search starting from index to do topological sort of
 * the compute graph. Function assumes `result` array is big enough to hold all
 * the indicies of the nodes in the compute graph.
 *
 * Returns number of elements written to result buffer.
 */
ADDLI_UInt ADDLI_topo_sort(ADDLI_Context ctx,
                           ADDLI_Index   index,
                           ADDLI_Index   *result);

/**
 * Allocates memory for all the compute nodes' value and grad matricies and
 * assigns each nodes' value and grad matrix pointers. Does not allocate grad
 * matrix memory of nodes that do not require grad. Allocates and assigns
 * memory in the provided order of nodes - ideally one returned by
 * `ADDLI_topo_sort`.
 */
void ADDLI_Context__init_value_and_grads(ADDLI_Context *ctx,
                                         ADDLI_UInt    n,
                                         ADDLI_Index   *order);

/**
 * Allocate a scratch buffer big enough to hold the max sized matrix. Used
 * during gradient computations.
 */
void ADDLI_Context__init_scratch_buffer(ADDLI_Context *ctx);

/**
 * Copy data into node's value. Does not perform any bounds check. Assumes data
 * matches the number of elements in node's matrix, i.e. assumes data has
 * nrows x ncols many items.
 */
void ADDLI_Context__set_value(ADDLI_Context ctx,
                              ADDLI_Index   i,
                              ADDLI_FLOAT_T *data);

/**
 * Run the computation.
 */
void ADDLI_compute_forward(ADDLI_Context ctx,
                           ADDLI_UInt    n,
                           ADDLI_Index   *order);

/**
 * Zero out all of the gradients.
 */
void ADDLI_zero_grad(ADDLI_Context ctx);

/**
 * Run the backward gradients of the computation.
 */
void ADDLI_compute_backward(ADDLI_Context ctx,
                            ADDLI_UInt    n,
                            ADDLI_Index   *order);

void ADDLI__matadd(uint64_t num_rows,
                   uint64_t num_cols,
                   float    *A,
                   float    *B,
                   float    *result);

void ADDLI__matmul(uint64_t num_rows_A,
                   uint64_t num_cols_A,
                   float    *A,
                   uint64_t num_rows_B,
                   uint64_t num_cols_B,
                   float    *B,
                   float    *result);

void ADDLI__matmul_transposed(uint64_t num_rows_A,
                              uint64_t num_cols_A,
                              bool     A_t,
                              float    *A,
                              uint64_t num_rows_B,
                              uint64_t num_cols_B,
                              bool     B_t,
                              float    *B,
                              float    *result);

void ADDLI__relu(uint64_t num_rows,
                 uint64_t num_cols,
                 float    *A,
                 float    *result);

void ADDLI__mse(uint64_t num_rows,
                uint64_t num_cols,
                float    *A,
                float    *B,
                float    *result);
#endif


#ifdef ADDLI_IMPLEMENTATION

ADDLI_Index ADDLI_Context__push(ADDLI_Context *ctx, ADDLI_Node n) {
    if (ctx->capacity == 0) {
        ctx->capacity = ADDLI_COMPUTE_GRAPH_INIT_CAP;
        ctx->graph = (ADDLI_Node*) ADDLI_CALLOC(ctx->capacity, sizeof(ADDLI_Node));
        if (ctx->graph == NULL) {
            ADDLI_PANIC("Something went wrong. Couldn't initialize compute graph.");
        }
        ctx->graph[0] = (ADDLI_Node) { 0 };
        ctx->pos = 1;
    }
    else if (ctx->pos >= ctx->capacity) {
        ctx->capacity *= 2;
        ctx->graph = (ADDLI_Node*) ADDLI_REALLOC(ctx->graph, ctx->capacity * sizeof(ADDLI_Node));
        if (ctx->graph == NULL) {
            ADDLI_PANIC("Something went wrong. Couldn't realloc compute graph.");
        }
    }

    ADDLI_Index pos = ctx->pos++;
    ctx->graph[pos] = n;

    return pos;
}

ADDLI_Index ADDLI_Context__push_none(ADDLI_Context *ctx,
                                     ADDLI_UInt nrows,
                                     ADDLI_UInt ncols,
                                     bool requires_grad) {
    return ADDLI_Context__push(ctx, (ADDLI_Node) {
        .parents        = { 0, 0 },
        .nrows          = nrows,
        .ncols          = ncols,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = requires_grad,
        .op             = ADDLI_OP_NONE
    });
}

ADDLI_Index ADDLI_Context__push_add(ADDLI_Context *ctx, ADDLI_Index a, ADDLI_Index b) {
    ADDLI_DEBUG_EXPR(
        if (a >= ctx->pos || b >= ctx->pos) {
            ADDLI_PANIC("Provided out of bounds index.");
        }
    );

    ADDLI_Node node_a = ctx->graph[a];
    ADDLI_Node node_b = ctx->graph[b];

    ADDLI_DEBUG_EXPR(
        if (node_a.nrows != node_b.nrows || node_a.ncols != node_b.ncols) {
            ADDLI_PANIC("Trying to create node of type ADDLI_OP_ADD with mismatched matrix sizes.");
        }
    );

    ADDLI_UInt nrows = node_a.nrows;
    ADDLI_UInt ncols = node_a.ncols;

    return ADDLI_Context__push(ctx, (ADDLI_Node) {
        .parents        = { a, b },
        .nrows          = nrows,
        .ncols          = ncols,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = node_a.requires_grad | node_b.requires_grad,
        .op             = ADDLI_OP_ADD
    });
}

ADDLI_Index ADDLI_Context__push_mul(ADDLI_Context *ctx, ADDLI_Index a, ADDLI_Index b) {
    ADDLI_DEBUG_EXPR(
        if (a >= ctx->pos || b >= ctx->pos) {
            ADDLI_PANIC("Provided out of bounds index.");
        }
    );

    ADDLI_Node node_a = ctx->graph[a];
    ADDLI_Node node_b = ctx->graph[b];

    ADDLI_DEBUG_EXPR(
        if (node_a.ncols != node_b.nrows) {
            ADDLI_PANIC("Trying to create node of type ADDLI_OP_MUL with incompatible matrix sizes.");
        }
    );

    return ADDLI_Context__push(ctx, (ADDLI_Node) {
        .parents        = { a, b },
        .nrows          = node_a.nrows,
        .ncols          = node_b.ncols,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = node_a.requires_grad | node_b.requires_grad,
        .op             = ADDLI_OP_MUL
    });
}

ADDLI_Index ADDLI_Context__push_relu(ADDLI_Context *ctx, ADDLI_Index i) {
    ADDLI_DEBUG_EXPR(
        if (i >= ctx->pos) {
            ADDLI_PANIC("Provided out of bounds index.");
        }
    );

    ADDLI_Node node_i = ctx->graph[i];

    return ADDLI_Context__push(ctx, (ADDLI_Node) {
        .parents        = { i, 0 },
        .nrows          = node_i.nrows,
        .ncols          = node_i.ncols,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = node_i.requires_grad,
        .op             = ADDLI_OP_RELU
    });
}

ADDLI_Index ADDLI_Context__push_mse(ADDLI_Context *ctx, ADDLI_Index a, ADDLI_Index b) {
    ADDLI_DEBUG_EXPR(
        if (a >= ctx->pos || b >= ctx->pos) {
            ADDLI_PANIC("Provided out of bounds index.");
        }
    );

    ADDLI_Node node_a = ctx->graph[a];
    ADDLI_Node node_b = ctx->graph[b];

    ADDLI_DEBUG_EXPR(
        if (node_a.nrows != node_b.nrows || node_a.ncols != node_b.ncols) {
            ADDLI_PANIC("Trying to create node of type ADDLI_OP_MSE with mismatched matrix sizes.");
        }
    );

    return ADDLI_Context__push(ctx, (ADDLI_Node) {
        .parents        = { a, b },
        .nrows          = node_a.nrows,
        .ncols          = node_a.ncols,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = node_a.requires_grad | node_b.requires_grad,
        .op             = ADDLI_OP_MSE
    });
}

ADDLI_UInt ADDLI_topo_sort(ADDLI_Context ctx, ADDLI_Index index, ADDLI_Index *result) {
    ADDLI_DEBUG_EXPR(
        if (index >= ctx.pos)
            ADDLI_PANIC("Out of bounds index.");
    );

    bool *visited = ADDLI_CALLOC(ctx.pos, sizeof(bool));
    for (ADDLI_UInt i = 0; i < ctx.pos; i++) {
        visited[i] = false;
    }

    ADDLI_Index *stack = ADDLI_CALLOC(ctx.pos, sizeof(ADDLI_Index));
    ADDLI_UInt stack_count = 0;

    ADDLI_UInt result_idx = 0;

    ADDLI_Node curr;

    stack[stack_count++] = index;

    while (stack_count--) {
        index = stack[stack_count];
        if (visited[index]) continue;

        result[result_idx++] = index;
        visited[index] = true;

        curr = ctx.graph[index];

        if (curr.parents[0] != 0 && !visited[curr.parents[0]]) {
            stack[stack_count++] = curr.parents[0];
        }
        if (curr.parents[1] != 0 && !visited[curr.parents[1]]) {
            stack[stack_count++] = curr.parents[1];
        }
    }

    ADDLI_FREE(stack);
    ADDLI_FREE(visited);

    return result_idx;
}

void ADDLI_Context__init_value_and_grads(ADDLI_Context *ctx, ADDLI_UInt n, ADDLI_Index *order) {
    uint64_t total = 0;

    for (ADDLI_UInt i = 0; i < n; i++) {
        ADDLI_Index idx = order[i];
        uint64_t mat_size = ctx->graph[idx].nrows * ctx->graph[idx].ncols;

        if (!mat_size) continue;

        total += mat_size;
        if (ctx->graph[idx].requires_grad) {
            total += mat_size;
        }
    }

    ctx->data = ADDLI_CALLOC(total, sizeof(*ctx->data));

    if (!ctx->data) {
        ADDLI_PANIC("Could not allocate memory for data.");
    }

    float *pos = ctx->data;

    for (ADDLI_UInt i = 0; i < n; i++) {
        ADDLI_Index idx = order[i];
        uint64_t mat_size = ctx->graph[idx].nrows * ctx->graph[idx].ncols;

        if (!mat_size) continue;

        ctx->graph[idx].values = pos;
        pos += mat_size;

        if (ctx->graph[idx].requires_grad) {
            ctx->graph[idx].grads = pos;
            pos += mat_size;
        }
    }
}

void ADDLI_Context__init_scratch_buffer(ADDLI_Context *ctx) {
    uint64_t max_mat_size = 0;
    for (ADDLI_UInt i = 0; i < ctx->pos; i++) {
        uint64_t mat_size = ctx->graph[i].nrows * ctx->graph[i].ncols;
        if (mat_size > max_mat_size) max_mat_size = mat_size;
    }

    ctx->scratch = ADDLI_CALLOC(max_mat_size, sizeof(*ctx->scratch));
    if (!ctx->scratch) ADDLI_PANIC("Could not allocate scratch buffer memory.");
}

void ADDLI_Context__set_value(ADDLI_Context ctx, ADDLI_Index i, ADDLI_FLOAT_T *data) {
    for (uint64_t i = 0; i < ctx.graph[i].nrows * ctx.graph[i].ncols; i++) {
        ctx.graph[i].values[i] = data[i];
    }
}

void ADDLI_compute_forward(ADDLI_Context ctx, ADDLI_UInt n, ADDLI_Index *order) {
    ADDLI_PANIC("Not implemented");
}

void ADDLI_zero_grad(ADDLI_Context ctx) {
    ADDLI_PANIC("Not implemented");
}

void ADDLI_compute_backward(ADDLI_Context ctx, ADDLI_UInt n, ADDLI_Index *order) {
    ADDLI_PANIC("Not implemented");
}


#if 0

void ADDLI_compute_forward(ADDLI_ComputeGraph g, uint64_t n, uint64_t *order) {
    ADDLI_DEBUG_EXPR(
        if (order == NULL) ADDLI_PANIC("order is null for some reason")
    )
    for (uint64_t i = n - 1; i != -1; i--) {
        ADDLI_Node var = ADDLI_ITON(g, order[i]);
        ADDLI_Node parent1 = ADDLI_ITON(g, var.parents[0]);
        ADDLI_Node parent2 = ADDLI_ITON(g, var.parents[1]);

        switch (var.op) {
            case ADDLI_OP_ADD: {
                ADDLI_DEBUG_EXPR(
                    if (parent1.nrows != parent2.nrows || parent1.ncols != parent2.ncols) {
                        ADDLI_PANIC("Mismatched matrix dimensions when adding matricies")
                    }
                )
                ADDLI__matadd(parent1.nrows,
                              parent1.ncols,
                              parent1.value,
                              parent2.value,
                              var.value);
            } break;
            case ADDLI_OP_MUL: {
                ADDLI_DEBUG_EXPR(
                    if (parent1.ncols != parent2.nrows || var.nrows != parent1.nrows ||
                        var.ncols != parent2.ncols) {
                        ADDLI_PANIC("Mismatched matrix dimensions when multiplying matricies")
                    }
                )
                ADDLI__matmul(parent1.nrows,
                              parent1.ncols,
                              parent1.value,
                              parent2.nrows,
                              parent2.ncols,
                              parent2.value,
                              var.value);
            } break;
            case ADDLI_OP_RELU: {
                ADDLI_DEBUG_EXPR(
                    if (var.nrows != parent1.nrows || var.ncols != parent1.ncols) {
                        ADDLI_PANIC("Mismatched matrix dimensions when performing relu")
                    }
                )
                ADDLI__relu(parent1.nrows, parent1.ncols, parent1.value, var.value);
            } break;
            case ADDLI_OP_MSE:
            {
                ADDLI_DEBUG_EXPR(
                    if (var.nrows != 1 || var.ncols != 1) {
                        ADDLI_PANIC("Mismatched matrix dimensions when performing MSE")
                    }
                )
                ADDLI__mse(parent1.nrows,
                           parent1.ncols,
                           parent1.value,
                           parent2.value,
                           var.value);
            } break;
            case ADDLI_OP_NONE: break;
            default:
                ADDLI_PANIC("Unknown / unimplemented operation: hit default case")
        }
    }
}

void ADDLI_compute_backward(ADDLI_ComputeGraph g, uint64_t n, uint64_t *order) {
    ADDLI_DEBUG_EXPR(
        if (order == NULL) {
            ADDLI_PANIC("order can't be null in compute_backward")
        }

        ADDLI_Node node = ADDLI_ITON(g, order[0]);
        if (node.nrows != 1 || node.ncols != 1) {
            ADDLI_PANIC("Final node in compute graph must be a scalar")
        }
    )

    g.graph[order[0]].grad[0] = 1.0f;

    for (uint64_t i = 0; i < n; i++) {
        ADDLI_Node curr_node = ADDLI_ITON(g, order[i]);

        if (!curr_node.requires_grad) {
            continue;
        }

        ADDLI_Node parent1 = ADDLI_ITON(g, curr_node.parents[0]);
        ADDLI_Node parent2 = ADDLI_ITON(g, curr_node.parents[1]);

        switch (curr_node.op) {
            case ADDLI_OP_ADD: {
                if (parent1.requires_grad) {
                    for (uint64_t i = 0; i < parent1.nrows * parent1.ncols; i++) {
                        parent1.grad[i] += curr_node.grad[i];
                    }
                }
                if (parent2.requires_grad) {
                    for (uint64_t i = 0; i < parent1.nrows * parent1.ncols; i++) {
                        parent2.grad[i] += curr_node.grad[i];
                    }
                }
            } break;
            case ADDLI_OP_MUL: {
                // parent1 * parent2
                if (parent1.requires_grad) {
                    // TODO: this is WRONG! we can't just replace the grad
                    //       we must add to the grad
                    //       so we need to do the multiplication on a scratch
                    //       buffer or something
                    ADDLI__matmul_transposed(curr_node.nrows,
                                             curr_node.ncols,
                                             false,
                                             curr_node.grad,
                                             parent2.nrows,
                                             parent2.ncols,
                                             true,
                                             parent2.value,
                                             parent1.grad);
                }
                if (parent2.requires_grad) {
                    // TODO: this is WRONG! we can't just replace the grad
                    //       we must add to the grad
                    //       so we need to do the multiplication on a scratch
                    //       buffer or something
                    ADDLI__matmul_transposed(parent1.nrows,
                                             parent1.ncols,
                                             true,
                                             parent1.value,
                                             curr_node.nrows,
                                             curr_node.ncols,
                                             false,
                                             curr_node.grad,
                                             parent2.grad);
                }
            } break;
            case ADDLI_OP_RELU: {
                if (parent1.requires_grad) {
                    for (uint64_t i = 0; i < parent1.nrows * parent1.ncols; i++) {
                        parent1.grad[i] += parent1.value[i] > 0 ?
                                           curr_node.grad[i] :
                                           0;
                    }
                }
            } break;
            case ADDLI_OP_MSE: {
                float n = parent1.nrows * parent1.ncols;
                if (parent1.requires_grad) {
                    for (uint64_t row = 0; row < parent1.nrows; row++) {
                        for (uint64_t col = 0; col < parent1.ncols; col++) {
                            uint64_t i = row * parent1.nrows + col;
                            parent1.grad[i] += (2.0 / n) *
                                               (parent1.value[i] - parent2.value[i]);
                        }
                    }
                }
                if (parent2.requires_grad) {
                    for (uint64_t row = 0; row < parent1.nrows; row++) {
                        for (uint64_t col = 0; col < parent1.ncols; col++) {
                            uint64_t i = row * parent1.nrows + col;
                            parent2.grad[i] += (2.0 / n) *
                                               (parent2.value[i] - parent1.value[i]);
                        }
                    }
                }
            } break;

            case ADDLI_OP_NONE: break;
            default:
                ADDLI_PANIC("Unknown / unimplemented op backward. Hit default case")
        }
    }
}

void ADDLI__matadd(uint64_t num_rows,
                   uint64_t num_cols,
                   float *A,
                   float *B,
                   float *result) {
    for (uint64_t row = 0; row < num_rows; row++) {
        for (uint64_t col = 0; col < num_cols; col++) {
            uint64_t index = row * num_cols + col;
            result[index] = A[index] + B[index];
        }
    }
}

void ADDLI__matrix_add(ADDLI_Node a, ADDLI_Node b, ADDLI_Node result) {
    for (uint64_t row = 0; row < a.nrows; row++) {
        for (uint64_t col = 0; col < a.ncols; col++) {
            result.value[row * result.ncols + col] =
                (float) a.value[row * a.ncols + col] +
                (float) b.value[row * a.ncols + col];
        }
    }
}

void ADDLI__matmul(uint64_t num_rows_A,
                   uint64_t num_cols_A,
                   float *A,
                   uint64_t num_rows_B,
                   uint64_t num_cols_B,
                   float *B,
                   float *result) {
    for (uint64_t i = 0; i < num_rows_A * num_cols_B; i++) {
        result[i] = 0.0f;
    }

    for (uint64_t a_row = 0; a_row < num_rows_A; a_row++) {
        for (uint64_t a_col = 0; a_col < num_cols_A; a_col++) {
            for (uint64_t b_col = 0; b_col < num_cols_B; b_col++) {
                result[a_row * num_cols_B + b_col] +=
                    A[a_row * num_cols_A + a_col] *
                    B[a_col * num_cols_B + b_col];
            }
        }
    }
}

void ADDLI__matmul_transposed(uint64_t num_rows_A,
                              uint64_t num_cols_A,
                              bool A_t,
                              float *A,
                              uint64_t num_rows_B,
                              uint64_t num_cols_B,
                              bool B_t,
                              float *B,
                              float *result) {
    if (!A_t && !B_t) {
        ADDLI__matmul(num_rows_A, num_cols_A, A, num_rows_B, num_cols_B, B, result);
        return;
    }

    uint64_t num_rows_result = A_t? num_cols_A : num_rows_A;
    uint64_t num_cols_result = B_t? num_rows_B : num_cols_B;

    for (uint64_t i = 0; i < num_rows_result * num_cols_result; i++) {
        result[i] = 0.0f;
    }

    if (!A_t && B_t) {
        for (uint64_t a_row = 0; a_row < num_rows_A; a_row++) {
            for (uint64_t a_col = 0; a_col < num_cols_A; a_col++) {
                for (uint64_t b_row = 0; b_row < num_rows_B; b_row++) {
                    result[a_row * num_cols_result + b_row] +=
                        A[a_row * num_cols_A + a_col] *
                        B[b_row * num_cols_B + a_col];
                }
            }
        }
    }
    else if (A_t && !B_t) {
        for (uint64_t a_row = 0; a_row < num_rows_A; a_row++) {
            for (uint64_t a_col = 0; a_col < num_cols_A; a_col++) {
                for (uint64_t b_col = 0; b_col < num_cols_B; b_col++) {
                    result[a_col * num_cols_result + b_col] +=
                        A[a_row * num_cols_A + a_col] *
                        B[a_row * num_cols_B + b_col];
                }
            }
        }
    }
    else {
        for (uint64_t a_col = 0; a_col < num_cols_A; a_col++) {
            for (uint64_t a_row = 0; a_row < num_rows_A; a_row++) {
                for (uint64_t b_col = 0; b_col < num_cols_B; b_col++) {
                    result[a_col * num_cols_result + b_col] +=
                        A[a_row * num_cols_A + a_col] *
                        B[a_row * num_cols_B + b_col];
                }
            }
        }
    }
}

void ADDLI__relu(uint64_t num_rows, uint64_t num_cols, float *A, float *result) {
    for (uint64_t i = 0; i < num_rows * num_cols; i++) {
        result[i] = A[i] > 0 ? A[i] : 0.0f;
    }
}

void ADDLI__mse(uint64_t num_rows, uint64_t num_cols, float *A, float *B, float *result) {
    result[0] = 0.0f;
    for (uint64_t batch = 0; batch < num_rows; batch++) {
        for (uint64_t i = 0; i < num_cols; i++) {
            uint64_t index = batch * num_cols + i;
            float sq_err = (A[index] - B[index]) * (A[index] - B[index]);
            result[0] += sq_err;
        }
    }
    result[0] /= (float) (num_rows * num_cols);
}
#endif

#endif

