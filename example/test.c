#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"


#define RELU(a) ADDLI_Context__push_relu(&ctx, (a))
#define ADD(a, b) ADDLI_Context__push_add(&ctx, (a), (b))
#define MUL(a, b) ADDLI_Context__push_mul(&ctx, (a), (b))
#define MAT(nrow, ncol, grad) ADDLI_Context__push_none(&ctx, (nrow), (ncol), (grad))
#define VEC(n, grad) ADDLI_Context__push_none(&ctx, 1, (n), (grad))

void mat_print(ADDLI_Node n) {
    printf("[%s]", ADDLI_OP_TO_STR[n.op]);
    printf("\n");
    for (ADDLI_UInt i = 0; i < n.nrows; i++) {
        for (ADDLI_UInt j = 0; j < n.ncols; j++) {
            printf(" %f ",
                   n.values[i * n.ncols + j]);
        }
        printf("\n");
    }
}

void grad_print(ADDLI_Node n) {
    if (!n.requires_grad) return;
    printf("[%s]", ADDLI_OP_TO_STR[n.op]);
    printf("\n");
    for (ADDLI_UInt i = 0; i < n.nrows; i++) {
        for (ADDLI_UInt j = 0; j < n.ncols; j++) {
            printf(" %f ",
                   n.grads[i * n.ncols + j]);
        }
        printf("\n");
    }
}


int main(int argc, char **argv) {
    ADDLI_Context ctx = { 0 };

    ADDLI_Index x = VEC(3, false);
    ADDLI_Index b = VEC(3, true);
    ADDLI_Index w = MAT(3, 3, true);
    ADDLI_Index relu = RELU(ADD(MUL(x, w), b));

    ADDLI_Index out = ADD(x, relu);

    ADDLI_Index y = VEC(3, false);
    ADDLI_Index loss = ADDLI_Context__push_mse(&ctx, out, y);


    for (ADDLI_UInt i = 1; i < ctx.pos; i++) {
        printf(" [%d]%s(%d, %d) ",
               i,
               ADDLI_OP_TO_STR[ctx.graph[i].op],
               ctx.graph[i].parents[0],
               ctx.graph[i].parents[1]);
        if (i != ctx.pos - 1) {
            printf("-->");
        }
    }
    printf("\n");

    ADDLI_topo_sort(&ctx, 0);

    for (ADDLI_UInt i = 1; i < ctx.topo_order[0]; i++) {
        ADDLI_Node node = ctx.graph[ctx.topo_order[i]];

        printf(" [%d]%s(%d, %d) ",
               ctx.topo_order[i],
               ADDLI_OP_TO_STR[node.op],
               node.parents[0],
               node.parents[1]);
        if (i != ctx.topo_order[0] - 1) {
            printf("<--");
        }
    }
    printf("\n");


    ADDLI_Context__init_value_and_grads(&ctx);

    for (ADDLI_UInt i = 1; i < ctx.topo_order[0]; i++) {
        ADDLI_Node node = ctx.graph[ctx.topo_order[i]];
        printf("--[%d] Values @ %p Grads @ %p\n", ctx.topo_order[i], node.values, node.grads);
    }

    ADDLI_FLOAT_T x_data[] = { 1.0f, 1.0f, 1.0f };
    ADDLI_FLOAT_T b_data[] = { 0.0f, -2.0f, 2.0f };
    ADDLI_FLOAT_T w_data[] = {
        1.0f, 0.0f, 0.0f, 
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };

    ADDLI_Context__init_scratch_buffer(&ctx);

    ADDLI_Context__set_value(ctx, x, x_data);
    ADDLI_Context__set_value(ctx, b, b_data);
    ADDLI_Context__set_value(ctx, w, w_data);

    ADDLI_compute_forward(ctx);

    mat_print(ctx.graph[x]);
    mat_print(ctx.graph[w]);
    mat_print(ctx.graph[b]);
    mat_print(ctx.graph[relu]);
    mat_print(ctx.graph[out]);

    ADDLI_zero_grad(ctx);
    ADDLI_compute_backward(ctx);

    for (ADDLI_UInt i = 1; i < ctx.topo_order[0]; i++) {
        grad_print(ctx.graph[ctx.topo_order[i]]);
    }

    ADDLI_UInt layer_sizes[] = { 3, 3, 3 };

    ADDLI_FCN fcn = ADDLI_FCN_define(3, layer_sizes, 10);

    ADDLI_FCN_set_loss_op(&fcn, ADDLI_OP_MSE);
    ADDLI_FCN_alloc_layers(&fcn);

    for (ADDLI_UInt i = 1; i < fcn.ctx.topo_order[0]; i++) {
        ADDLI_Node node = fcn.ctx.graph[fcn.ctx.topo_order[i]];
        printf("--[%d] Values @ %p Grads @ %p\n", fcn.ctx.topo_order[i], node.values, node.grads);
    }

    return 0;
}
