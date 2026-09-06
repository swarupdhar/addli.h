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
        fprintf(stderr, "[PANIC] " str "\n");                                  \
        exit(-1);                                                              \
    } while (0);
#define ADDLI_TODO() ADDLI_PANIC("TODO: " ADDLI_XSTR(__FILE__) ":" ADDLI_XSTR(__LINE__));

#ifdef ADDLI_DEBUG
#   define ADDLI_DEBUG_EXPR(expr) expr
#else
#   define ADDLI_DEBUG_EXPR(expr)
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
    uint64_t index;
    uint64_t parents[2];
    uint64_t nrows;
    uint64_t ncols;
    float *value;
    float *grad;
    bool requires_grad;
    ADDLI_Op op;
} ADDLI_Node;

#define ADDLI_COMPUTE_GRAPH_INIT_CAP 8

typedef struct {
    uint64_t capacity;
    uint64_t pos;
    ADDLI_Node *graph;
} ADDLI_ComputeGraph;

#ifdef ADDLI_DEBUG
    ADDLI_Node ADDLI__debug_get_node(ADDLI_ComputeGraph g, uint64_t index) {
        if (index >= g.capacity) {
            ADDLI_PANIC("Index out of bounds in ADDLI__debug_get_node")
        }
        return g.graph[index];
    }
#   define ADDLI_ITON(g, i) ADDLI__debug_get_node((g), (i))
#else
#   define ADDLI_ITON(g, i) ((g).graph[(i)])
#endif


uint64_t ADDLI__Node_push(ADDLI_ComputeGraph *g,
                          ADDLI_Node         var);

uint64_t ADDLI__Node_none(ADDLI_ComputeGraph *g,
                          uint64_t           nrows,
                          uint64_t           ncols,
                          bool               requires_grad);

uint64_t ADDLI__Node_add(ADDLI_ComputeGraph *g,
                         uint64_t           param_a_idx,
                         uint64_t           param_b_idx);

uint64_t ADDLI__Node_mul(ADDLI_ComputeGraph *g,
                         uint64_t           param_a_idx,
                         uint64_t           param_b_idx);

uint64_t ADDLI__Node_relu(ADDLI_ComputeGraph *g,
                          uint64_t           param_idx);

uint64_t ADDLI__Node_mse(ADDLI_ComputeGraph *g,
                         uint64_t param_a_idx,
                         uint64_t param_b_idx);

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


uint64_t ADDLI_topo_sort(ADDLI_ComputeGraph g,
                         uint64_t           index,
                         uint64_t           *result);

void ADDLI_zero_grads(ADDLI_ComputeGraph g,
                      uint64_t           n,
                      uint64_t           *order);

void ADDLI_compute_forward(ADDLI_ComputeGraph g,
                           uint64_t           n,
                           uint64_t           *order);

void ADDLI_compute_backward(ADDLI_ComputeGraph g,
                            uint64_t           n,
                            uint64_t           *order);

#endif


#ifdef ADDLI_IMPLEMENTATION

uint64_t ADDLI__Node_push(ADDLI_ComputeGraph *g, ADDLI_Node var) {
    if (g->capacity == 0) {
        g->capacity = ADDLI_COMPUTE_GRAPH_INIT_CAP;
        g->pos = 1;
        g->graph = (ADDLI_Node*) calloc(g->capacity, sizeof(ADDLI_Node));
        if (g->graph == NULL) {
            ADDLI_PANIC("WTF could not alloc memory to init compute graph")
        }
    }
    else if (g->pos >= g->capacity) {
        g->capacity *= 2;
        g->graph = (ADDLI_Node*) realloc(g->graph, g->capacity * sizeof(ADDLI_Node));
        if (g->graph == NULL) {
            ADDLI_PANIC("Could not realloc more memory for compute graph")
        }
    }

    uint64_t pos = g->pos++;
    g->graph[pos] = var;
    g->graph[pos].index = pos;

    return pos;
}

uint64_t ADDLI__Node_none(ADDLI_ComputeGraph *g,
                          uint64_t nrows,
                          uint64_t ncols,
                          bool requires_grad) {
    ADDLI_Node var = (ADDLI_Node) {
        .index = 0,
        .parents = { 0, 0 },
        .nrows = nrows,
        .ncols = ncols,
        .value = (float*) calloc(nrows * ncols, sizeof(float)),
        .grad = (float*) calloc(nrows * ncols, sizeof(float)),
        .requires_grad = requires_grad,
        .op = ADDLI_OP_NONE,
    };

    return ADDLI__Node_push(g, var);
}

uint64_t ADDLI__Node_add(ADDLI_ComputeGraph *g,
                         uint64_t param_a_idx,
                         uint64_t param_b_idx) {
    uint64_t nrows = g->graph[param_a_idx].nrows;
    uint64_t ncols = g->graph[param_a_idx].ncols;
    bool requires_grad = g->graph[param_a_idx].requires_grad ||
                         g->graph[param_b_idx].requires_grad;

    ADDLI_Node var = (ADDLI_Node) {
        .index = 0,
        .parents = { param_a_idx, param_b_idx },
        .nrows = nrows,
        .ncols = ncols,
        .value = (float*) calloc(nrows * ncols, sizeof(float)),
        .grad = requires_grad? (float*) calloc(nrows * ncols, sizeof(float)) : NULL,
        .requires_grad = requires_grad,
        .op = ADDLI_OP_ADD,
    };

    return ADDLI__Node_push(g, var);
}

uint64_t ADDLI__Node_mul(ADDLI_ComputeGraph *g,
                         uint64_t param_a_idx,
                         uint64_t param_b_idx) {
    uint64_t nrows = g->graph[param_a_idx].nrows;
    uint64_t ncols = g->graph[param_b_idx].ncols;
    bool requires_grad = g->graph[param_a_idx].requires_grad ||
                         g->graph[param_b_idx].requires_grad;

    ADDLI_Node var = (ADDLI_Node) {
        .index = 0,
        .parents = { param_a_idx, param_b_idx },
        .nrows = nrows,
        .ncols = ncols,
        .value = (float*) calloc(nrows * ncols, sizeof(float)),
        .grad = requires_grad? (float*) calloc(nrows * ncols, sizeof(float)) : NULL,
        .requires_grad = requires_grad,
        .op = ADDLI_OP_MUL,
    };

    return ADDLI__Node_push(g, var);
}

uint64_t ADDLI__Node_relu(ADDLI_ComputeGraph *g, uint64_t param_idx) {
    uint64_t nrows = g->graph[param_idx].nrows;
    uint64_t ncols = g->graph[param_idx].ncols;
    bool requires_grad = g->graph[param_idx].requires_grad;

    ADDLI_Node var = (ADDLI_Node) {
        .index = 0,
        .parents = { param_idx, 0 },
        .nrows = nrows,
        .ncols = ncols,
        .value = (float*) calloc(nrows * ncols, sizeof(float)),
        .grad = requires_grad? (float*) calloc(nrows * ncols, sizeof(float)) : NULL,
        .requires_grad = requires_grad,
        .op = ADDLI_OP_RELU,
    };

    return ADDLI__Node_push(g, var);
}

uint64_t ADDLI__Node_mse(ADDLI_ComputeGraph *g,
                         uint64_t param_a_idx,
                         uint64_t param_b_idx) {
    ADDLI_Node var = (ADDLI_Node) {
        .index = 0,
        .parents = { param_a_idx, param_b_idx },
        .nrows = 1,
        .ncols = 1,
        .value = (float*) calloc(1, sizeof(float)),
        .grad = (float*) calloc(1, sizeof(float)),
        .requires_grad = true,
        .op = ADDLI_OP_MSE,
    };

    return ADDLI__Node_push(g, var);
}

uint64_t ADDLI_topo_sort(ADDLI_ComputeGraph g, uint64_t index, uint64_t *result) {
    uint64_t *stack = (uint64_t*) calloc(g.pos, sizeof(uint64_t));
    uint64_t stack_count = 0;
    uint64_t result_idx = 0;

    stack[stack_count++] = index;

    while (stack_count--) {
        index = stack[stack_count];
        result[result_idx++] = index;

        ADDLI_Node curr_var = ADDLI_ITON(g, index);

        uint64_t parent1 = curr_var.parents[0];
        uint64_t parent2 = curr_var.parents[1];

        if (parent1) stack[stack_count++] = parent1;
        if (parent2) stack[stack_count++] = parent2;
    }

    free(stack);
    return result_idx;
}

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

