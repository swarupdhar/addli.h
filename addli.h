#ifndef ADDLI_H
#define ADDLI_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

// TODO: Add a NDArray structure and implement all operations on
//       that so we aren't just operating on raw float*. Have the NDArray be a
//       view into our big float* pool indexed by a number so we can realloc
//       the float* pool and implement a LinearAllocator. Implement all NDArray
//       operations including stuff like slicing, squeeze / unsqueeze,
//       transpose, unary ops, and all other useful binary ops. Need to think
//       about what to do with broadcasting - don't really want implicit
//       broadcast so maybe track explicitly whether an op needs to be
//       broadcasted or not via flags
// TODO: Find a more elegant way of supporting dynamic batch sizes (might be
//       resolved with Tensor / NDArray)
// TODO: Add way to extend op list, their implementation and grad calculations
//       dynamically during run time. Something like having a static table of
//       function pointers and a macro to register new operation and their
//       gradients that we can call dynamically during forwrard and backward
//       passes
// TODO: Implement a way to dump the computation graph in a graphviz file
// IDEA: Maybe even keep two separate compute graphs - one for the forward pass
//       and the other for the backward pass. The backward graph can be built
//       automatically alongside the forward graph and it can share the data
//       from the forward pass for its computation. Don't know what this would
//       get us ... maybe if we go the "JIT" route this can be useful. 
// IDEA: Crazy idea - have a way to "JIT" compile the computation graph both
//       forward and backward parts, load that into mmapped page with execute
//       permission and run that - basically remove the need to interprete the
//       graph and check the op since we assume the graph will not change. This
//       is not really "JIT" but more like condensing the compute graph by
//       removing the conditional checking of the operations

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

typedef ADDLI_FLOAT_T ADDLI_Float;

#define ADDLI_OP_LIST(DO) \
    DO(ADDLI_OP_NONE) \
    DO(ADDLI_OP_ADD) \
    DO(ADDLI_OP_ADD_BC_ROW) \
    DO(ADDLI_OP_ADD_BC_COL) \
    DO(ADDLI_OP_MUL) \
    DO(ADDLI_OP_RELU) \
    DO(ADDLI_OP__LOSS_FN_START) \
    DO(ADDLI_OP_MSE)

#define ADDLI_DEFINE_ENUM(op_name) op_name,
typedef enum {
    ADDLI_OP_LIST(ADDLI_DEFINE_ENUM)
} ADDLI_Op;

#define ADDLI_STRINGIFY_ENUM(op_name) ADDLI_STR(op_name),
static const char *ADDLI_OP_TO_STR[] = {
    ADDLI_OP_LIST(ADDLI_STRINGIFY_ENUM)
};

typedef struct {
    ADDLI_Index parents[2];
    ADDLI_UInt  nrows;
    ADDLI_UInt  ncols;
    ADDLI_Float *values;
    ADDLI_Float *grads;
    bool        requires_grad;
    ADDLI_Op    op;
} ADDLI_Node;

#define ADDLI_COMPUTE_GRAPH_INIT_CAP 64

typedef struct {
    ADDLI_UInt  capacity;
    ADDLI_Index pos;
    ADDLI_Node  *graph;
    ADDLI_Float *data;
    ADDLI_Float *scratch;
    ADDLI_Index *topo_order;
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
 * Push a node of op type ADDLI_OP_ADD_BC_ROW or ADDLI_OP_ADD_BC_COL
 * representing node(`a`) + node(`b`) with node(`b`) broadcasted row-wise if
 * bc_row is true otherwise broadcasted col-wise.
 */
ADDLI_Index ADDLI_Context__push_add_bc(ADDLI_Context *ctx,
                                       ADDLI_Index   a,
                                       ADDLI_Index   b,
                                       bool          bc_row);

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
 * the compute graph. If 0 is paased as the index then automatically sorts
 * starting from `ctx->pos - 1`, i.e. last node added to the graph. Stores the
 * results in `ctx->topo_order` and the first item, `ctx->topo_order[0]`,
 * stores the number of items in `ctx->topo_order` including the zeroth
 * element.
 */
void ADDLI_topo_sort(ADDLI_Context *ctx,
                     ADDLI_Index   index);

/**
 * Allocates memory for all the compute nodes' value and grad matricies and
 * assigns each nodes' value and grad matrix pointers. Does not allocate grad
 * matrix memory of nodes that do not require grad. Allocates and assigns
 * memory in the order specified in `ctx->topo_order`.
 */
void ADDLI_Context__init_value_and_grads(ADDLI_Context *ctx);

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
                              ADDLI_Float   *data);

/**
 * Run the computation.
 */
void ADDLI_compute_forward(ADDLI_Context ctx);

/**
 * Zero out all of the gradients.
 */
void ADDLI_zero_grad(ADDLI_Context ctx);

/**
 * Run the backward gradients of the computation.
 */
void ADDLI_compute_backward(ADDLI_Context ctx);

void ADDLI__matadd(ADDLI_UInt  num_rows,
                   ADDLI_UInt  num_cols,
                   ADDLI_Float *A,
                   ADDLI_Float *B,
                   ADDLI_Float *result);

void ADDLI__matmul(ADDLI_UInt  num_rows_A,
                   ADDLI_UInt  num_cols_A,
                   ADDLI_Float *A,
                   ADDLI_UInt  num_rows_B,
                   ADDLI_UInt  num_cols_B,
                   ADDLI_Float *B,
                   ADDLI_Float *result);

void ADDLI__matmul_transposed(ADDLI_UInt  num_rows_A,
                              ADDLI_UInt  num_cols_A,
                              bool        A_t,
                              ADDLI_Float *A,
                              ADDLI_UInt  num_rows_B,
                              ADDLI_UInt  num_cols_B,
                              bool        B_t,
                              ADDLI_Float *B,
                              ADDLI_Float *result);

void ADDLI__relu(ADDLI_UInt  num_rows,
                 ADDLI_UInt  num_cols,
                 ADDLI_Float *A,
                 ADDLI_Float *result);

void ADDLI__mse(ADDLI_UInt  num_rows,
                ADDLI_UInt  num_cols,
                ADDLI_Float *A,
                ADDLI_Float *B,
                ADDLI_Float *result);

typedef struct {
    ADDLI_Context ctx;
    ADDLI_Index   in_node;
    ADDLI_Index   out_node;
    ADDLI_Index   loss_data_node;
    ADDLI_Index   loss_out_node;
} ADDLI_FCN;

/**
 * Define the fully connected network architecture for the specified batch size.
 */
ADDLI_FCN ADDLI_FCN_define(ADDLI_UInt num_layers,
                           ADDLI_UInt *layer_sizes,
                           ADDLI_UInt batch_size);

/**
 * Set the loss operation for the fully connected network that will be used for
 * training later.
 */
void ADDLI_FCN_set_loss_op(ADDLI_FCN *fcn,
                           ADDLI_Op loss_op);

/**
 * Allocates the context value, grads and scratch buffers. Initializes weights
 * and biases with random uniform floats.
 */
void ADDLI_FCN_init_layers(ADDLI_FCN *fcn);

void ADDLI_FCN_set_target_data(ADDLI_FCN   *fcn,
                               ADDLI_Float *target_data);

void ADDLI_FCN_compute_forward(ADDLI_FCN   *fcn,
                               ADDLI_Float *input_data);

void ADDLI_FCN_update_weights(ADDLI_FCN   *fcn,
                              ADDLI_Float learning_rate);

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

ADDLI_Index ADDLI_Context__push_add_bc(ADDLI_Context *ctx,
                                       ADDLI_Index a,
                                       ADDLI_Index b,
                                       bool bc_row) {
    ADDLI_DEBUG_EXPR(
        if (a >= ctx->pos || b >= ctx->pos) {
            ADDLI_PANIC("Provided out of bounds index.");
        }
    );

    ADDLI_Node node_a = ctx->graph[a];
    ADDLI_Node node_b = ctx->graph[b];

    ADDLI_DEBUG_EXPR(
        if (bc_row && node_b.nrows != 1) {
            ADDLI_PANIC("Operation set to broadcast row-wise but node(`b`) isn't 1-dim");
        }
        if (!bc_row && node_b.ncols != 1) {
            ADDLI_PANIC("Operation set to broadcast col-wise but node(`b`) isn't 1-dim");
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
        .op             = bc_row? ADDLI_OP_ADD_BC_ROW : ADDLI_OP_ADD_BC_COL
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
        .nrows          = 1,
        .ncols          = 1,
        .values         = NULL,
        .grads          = NULL,
        .requires_grad  = node_a.requires_grad | node_b.requires_grad,
        .op             = ADDLI_OP_MSE
    });
}

void ADDLI_topo_sort(ADDLI_Context *ctx, ADDLI_Index index) {
    ADDLI_DEBUG_EXPR(
        if (index >= ctx->pos)
            ADDLI_PANIC("Out of bounds index.");
    );

    if (index == 0) {
        index = ctx->pos - 1;
    }

    ctx->topo_order = ADDLI_REALLOC(ctx->topo_order, ctx->pos * sizeof(ADDLI_Index));
    if (!ctx->topo_order) ADDLI_PANIC("Couldn't allocate memory for topological sort.");

    bool *visited = ADDLI_CALLOC(ctx->pos, sizeof(bool));
    for (ADDLI_UInt i = 0; i < ctx->pos; i++) {
        visited[i] = false;
    }

    ADDLI_Index *stack = ADDLI_CALLOC(ctx->pos, sizeof(ADDLI_Index));
    ADDLI_UInt stack_count = 0;

    ADDLI_UInt result_idx = 1;

    ADDLI_Node curr;

    stack[stack_count++] = index;

    while (stack_count--) {
        index = stack[stack_count];
        if (visited[index]) continue;

        ctx->topo_order[result_idx++] = index;
        visited[index] = true;

        curr = ctx->graph[index];

        if (curr.parents[0] != 0 && !visited[curr.parents[0]]) {
            stack[stack_count++] = curr.parents[0];
        }
        if (curr.parents[1] != 0 && !visited[curr.parents[1]]) {
            stack[stack_count++] = curr.parents[1];
        }
    }

    ADDLI_FREE(stack);
    ADDLI_FREE(visited);

    ctx->topo_order[0] = result_idx;
}

void ADDLI_Context__init_value_and_grads(ADDLI_Context *ctx) {
    if (!ctx->topo_order) {
        ADDLI_topo_sort(ctx, 0);
    }

    ADDLI_UInt n = ctx->topo_order[0];
    uint64_t total = 0;

    for (ADDLI_UInt i = 1; i < n; i++) {
        ADDLI_Index idx = ctx->topo_order[i];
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

    for (ADDLI_UInt i = 1; i < n; i++) {
        ADDLI_Index idx = ctx->topo_order[i];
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

void ADDLI_Context__set_value(ADDLI_Context ctx, ADDLI_Index n, ADDLI_Float *data) {
    for (uint64_t i = 0; i < ctx.graph[n].nrows * ctx.graph[n].ncols; i++) {
        ctx.graph[n].values[i] = data[i];
    }
}

void ADDLI_compute_forward(ADDLI_Context ctx) {
    ADDLI_DEBUG_EXPR(
        if (!ctx.topo_order) {
            ADDLI_PANIC("Context must have topo_order set before calling compute forward.");
        }
    );

    ADDLI_UInt n = ctx.topo_order[0];

    for (ADDLI_UInt i = 1; i < n; i++) {
        ADDLI_UInt reversed = n - i - 1;

        ADDLI_Node curr_node = ctx.graph[ctx.topo_order[reversed]];
        ADDLI_Node p1 = ctx.graph[curr_node.parents[0]];
        ADDLI_Node p2 = ctx.graph[curr_node.parents[1]];

        switch (curr_node.op) {
            case ADDLI_OP_NONE: break;
            case ADDLI_OP_ADD:
                ADDLI__matadd(curr_node.nrows,
                              curr_node.ncols,
                              p1.values,
                              p2.values,
                              curr_node.values);
                break;
            case ADDLI_OP_ADD_BC_ROW:
                for (ADDLI_UInt row = 0; row < curr_node.nrows; row++) {
                    for (ADDLI_UInt col = 0; col < curr_node.ncols; col++) {
                        curr_node.values[row * curr_node.ncols + col] =
                            p1.values[row * curr_node.ncols + col] +
                            p2.values[col];
                    }
                }
                break;
            case ADDLI_OP_ADD_BC_COL:
                for (ADDLI_UInt row = 0; row < p1.nrows; row++) {
                    for (ADDLI_UInt col = 0; col < p1.ncols; col++) {
                        curr_node.values[row * curr_node.ncols + col] =
                            p1.values[row * curr_node.ncols + col] +
                            p2.values[row];
                    }
                }
                break;
            case ADDLI_OP_MUL:
                ADDLI__matmul(p1.nrows,
                              p1.ncols,
                              p1.values,
                              p2.nrows,
                              p2.ncols,
                              p2.values,
                              curr_node.values);
                break;
            case ADDLI_OP_RELU:
                ADDLI__relu(curr_node.nrows,
                            curr_node.ncols,
                            p1.values,
                            curr_node.values);
                break;
            case ADDLI_OP_MSE:
                ADDLI__mse(curr_node.nrows,
                           curr_node.ncols,
                           p1.values,
                           p2.values,
                           curr_node.values);
                break;
            default:
                ADDLI_PANIC("Unknown operation.");
        }
    }
}

void ADDLI_zero_grad(ADDLI_Context ctx) {
    for (ADDLI_Index n = 0; n < ctx.pos; n++) {
        if (!ctx.graph[n].requires_grad) continue;
        for (uint64_t i = 0; i < ctx.graph[n].nrows * ctx.graph[n].ncols; i++) {
            ctx.graph[n].grads[i] = 0.0f;
        }
    }
}

void ADDLI_compute_backward(ADDLI_Context ctx) {
    ADDLI_DEBUG_EXPR(
        if (!ctx.topo_order)
            ADDLI_PANIC("Context must have topo_order set before calling compute forward.");
        if (!ctx.scratch)
            ADDLI_PANIC("Need scratch memory initialized to hold intermediate calculations.");
        ADDLI_Node node = ctx.graph[ctx.topo_order[1]];
        if (node.nrows != 1 || node.ncols != 1)
            ADDLI_PANIC("Final node / loss must be a scalar quantity.");
    );

    ADDLI_UInt n = ctx.topo_order[0];

    ctx.graph[ctx.topo_order[1]].grads[0] = 1.0f;

    for (ADDLI_UInt i = 1; i < n; i++) {
        ADDLI_Node curr_node = ctx.graph[ctx.topo_order[i]];
        if (!curr_node.requires_grad) continue;

        ADDLI_Node p1 = ctx.graph[curr_node.parents[0]];
        ADDLI_Node p2 = ctx.graph[curr_node.parents[1]];

        switch (curr_node.op) {
            case ADDLI_OP_NONE: break;
            case ADDLI_OP_ADD: {
                if (p1.requires_grad) {
                    ADDLI__matadd(curr_node.nrows,
                                  curr_node.ncols,
                                  curr_node.grads,
                                  p1.grads,
                                  p1.grads);
                }

                if (p2.requires_grad) {
                    ADDLI__matadd(curr_node.nrows,
                                  curr_node.ncols,
                                  curr_node.grads,
                                  p2.grads,
                                  p2.grads);
                }
            } break;
            case ADDLI_OP_ADD_BC_ROW: {
                if (p1.requires_grad) {
                    ADDLI__matadd(curr_node.nrows,
                                  curr_node.ncols,
                                  curr_node.grads,
                                  p1.grads,
                                  p1.grads);
                }

                if (p2.requires_grad) {
                    for (ADDLI_UInt row = 0; row < curr_node.nrows; row++) {
                        for (ADDLI_UInt col = 0; col < curr_node.ncols; col++) {
                            p2.grads[col] += curr_node.grads[row * curr_node.ncols + col];
                        }
                    }
                }
            } break;
            case ADDLI_OP_ADD_BC_COL: {
                if (p1.requires_grad) {
                    ADDLI__matadd(curr_node.nrows,
                                  curr_node.ncols,
                                  curr_node.grads,
                                  p1.grads,
                                  p1.grads);
                }

                if (p2.requires_grad) {
                    for (ADDLI_UInt row = 0; row < curr_node.nrows; row++) {
                        for (ADDLI_UInt col = 0; col < curr_node.ncols; col++) {
                            p2.grads[row] += curr_node.grads[row * curr_node.ncols + col];
                        }
                    }
                }

            } break;
            case ADDLI_OP_RELU: {
                if (p1.requires_grad) {
                    for (uint64_t j = 0; j < p1.nrows * p1.ncols; j++) {
                        p1.grads[j] += p1.values[j] > 0 ?
                                       curr_node.grads[j] :
                                       0;
                    }
                }
            } break;
            case ADDLI_OP_MUL: {
                if (p1.requires_grad) {
                    ADDLI__matmul_transposed(curr_node.nrows,
                                             curr_node.ncols,
                                             false,
                                             curr_node.grads,
                                             p2.nrows,
                                             p2.ncols,
                                             true,
                                             p2.values,
                                             ctx.scratch);
                    ADDLI__matadd(p1.nrows,
                                  p1.ncols,
                                  p1.grads,
                                  ctx.scratch,
                                  p1.grads);
                }
                if (p2.requires_grad) {
                    ADDLI__matmul_transposed(curr_node.nrows,
                                             curr_node.ncols,
                                             false,
                                             curr_node.grads,
                                             p1.nrows,
                                             p1.ncols,
                                             true,
                                             p1.values,
                                             ctx.scratch);
                    ADDLI__matadd(p2.nrows,
                                  p2.ncols,
                                  p2.grads,
                                  ctx.scratch,
                                  p2.grads);
                }
            } break;
            case ADDLI_OP_MSE: {
                float n = (float) p1.nrows * (float) p1.ncols;
                if (p1.requires_grad) {
                    for (uint64_t j = 0; j < p1.nrows * p1.ncols; j++) {
                        p1.grads[j] += (2.0 / n) * (p1.values[j] - p2.values[j]);
                    }
                }
                if (p2.requires_grad) {
                    for (uint64_t j = 0; j < p2.nrows * p2.ncols; j++) {
                        p2.grads[j] += (2.0 / n) * (p2.values[j] - p1.values[j]);
                    }
                }
            } break;
            default:
                ADDLI_PANIC("Unknown operation.");
        }
    }
}

void ADDLI__matadd(ADDLI_UInt num_rows,
                   ADDLI_UInt num_cols,
                   ADDLI_Float *A,
                   ADDLI_Float *B,
                   ADDLI_Float *result) {
    for (uint64_t i = 0; i < num_rows * num_cols; i++) {
            result[i] = A[i] + B[i];
    }
}

void ADDLI__matmul(ADDLI_UInt num_rows_A,
                   ADDLI_UInt num_cols_A,
                   ADDLI_Float *A,
                   ADDLI_UInt num_rows_B,
                   ADDLI_UInt num_cols_B,
                   ADDLI_Float *B,
                   ADDLI_Float *result) {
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

void ADDLI__matmul_transposed(ADDLI_UInt num_rows_A,
                              ADDLI_UInt num_cols_A,
                              bool A_t,
                              ADDLI_Float *A,
                              ADDLI_UInt num_rows_B,
                              ADDLI_UInt num_cols_B,
                              bool B_t,
                              ADDLI_Float *B,
                              ADDLI_Float *result) {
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

void ADDLI__relu(ADDLI_UInt num_rows, ADDLI_UInt num_cols, ADDLI_Float *A, ADDLI_Float *result) {
    for (uint64_t i = 0; i < num_rows * num_cols; i++) {
        result[i] = A[i] > 0 ? A[i] : 0.0f;
    }
}

void ADDLI__mse(ADDLI_UInt num_rows,
                ADDLI_UInt num_cols,
                ADDLI_Float *A,
                ADDLI_Float *B,
                ADDLI_Float *result) {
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

ADDLI_FCN ADDLI_FCN_define(ADDLI_UInt num_layers, ADDLI_UInt *layer_sizes, ADDLI_UInt batch_size) {
    ADDLI_FCN fcn = (ADDLI_FCN) { 0 };

    ADDLI_Index x = ADDLI_Context__push_none(&fcn.ctx, batch_size, layer_sizes[0], false);

    fcn.in_node = x;

    for (ADDLI_UInt i = 1; i < num_layers; i++) {
        ADDLI_Index w = ADDLI_Context__push_none(&fcn.ctx,
                                                 layer_sizes[i - 1],
                                                 layer_sizes[i],
                                                 true);
        ADDLI_Index b = ADDLI_Context__push_none(&fcn.ctx,
                                                 1,
                                                 layer_sizes[i],
                                                 true);
        ADDLI_Index mul = ADDLI_Context__push_mul(&fcn.ctx,
                                                  x,
                                                  w);
        ADDLI_Index add = ADDLI_Context__push_add_bc(&fcn.ctx, mul, b, true);

        if (i == num_layers - 1) {
            x = add;
        }
        else {
            x = ADDLI_Context__push_relu(&fcn.ctx, add);
        }
    }
    fcn.out_node = x;

    return fcn;
}

void ADDLI_FCN_set_loss_op(ADDLI_FCN *fcn, ADDLI_Op loss_op) {
    ADDLI_DEBUG_EXPR(
        if (loss_op <= ADDLI_OP__LOSS_FN_START) ADDLI_PANIC("That's not a valid loss enum option.");
    );

    fcn->loss_data_node = ADDLI_Context__push_none(&fcn->ctx,
                                                   fcn->ctx.graph[fcn->out_node].nrows,
                                                   fcn->ctx.graph[fcn->out_node].ncols,
                                                   false);

    ADDLI_Node loss_node = (ADDLI_Node) {
        .parents = { fcn->out_node, fcn->loss_data_node },
        .nrows = 1,
        .ncols = 1,
        .values = NULL,
        .grads = NULL,
        .requires_grad = true,
        .op = loss_op
    };

    fcn->loss_out_node = ADDLI_Context__push(&fcn->ctx, loss_node);
}

void ADDLI_FCN_init_layers(ADDLI_FCN *fcn) {
    ADDLI_Context__init_value_and_grads(&fcn->ctx);
    ADDLI_Context__init_scratch_buffer(&fcn->ctx);

    for (ADDLI_UInt i = 1; i < fcn->ctx.topo_order[0]; i++) {
        if (fcn->ctx.topo_order[i] == fcn->in_node) continue;
        if (fcn->ctx.topo_order[i] == fcn->loss_data_node) continue;

        ADDLI_Node n = fcn->ctx.graph[fcn->ctx.topo_order[i]];

        if (n.op == ADDLI_OP_NONE) {
            for (uint64_t i = 0; i < n.nrows * n.ncols; i++) {
                n.values[i] = ((float) rand() / (float) RAND_MAX) * 2.0 - 1.0;
            }
        }
    }
}

void ADDLI_FCN_compute_forward(ADDLI_FCN *fcn, ADDLI_Float *input_data) {
    ADDLI_Context__set_value(fcn->ctx, fcn->in_node, input_data);
    ADDLI_compute_forward(fcn->ctx);
}

void ADDLI_FCN_set_target_data(ADDLI_FCN *fcn, ADDLI_Float *target_data) {
    ADDLI_Context__set_value(fcn->ctx, fcn->loss_data_node, target_data);
}

void ADDLI_FCN_update_weights(ADDLI_FCN *fcn, ADDLI_Float learning_rate) {
    ADDLI_zero_grad(fcn->ctx);
    ADDLI_compute_backward(fcn->ctx);
    ADDLI_PANIC("Not implemented");
}

#endif

