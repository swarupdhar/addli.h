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
    ADDLI_UInt layer_sizes[] = { 3, 3, 3 };

    ADDLI_FCN fcn = ADDLI_FCN_define(3, layer_sizes, 3);

    ADDLI_FCN_set_loss_op(&fcn, ADDLI_OP_MSE);
    ADDLI_FCN_init_layers(&fcn);

    ADDLI_Float input_data[] = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
    };

    ADDLI_Float target_data[] = {
        0.0f, 0.0f, 1.0f,
        2.0f, 0.0f, 0.0f,
        2.0f, 0.0f, 5.0f,
    };

    ADDLI_FCN_set_target_data(&fcn, target_data);
    ADDLI_FCN_compute_forward(&fcn, input_data);

    for (ADDLI_UInt i = 1; i < fcn.ctx.topo_order[0]; i++) {
        ADDLI_Node node = fcn.ctx.graph[fcn.ctx.topo_order[i]];
        printf("--[%d] Values @ %p Grads @ %p\n", fcn.ctx.topo_order[i], node.values, node.grads);
        mat_print(node);
    }

    ADDLI_FCN_update_weights(&fcn, 0.001f);

    for (ADDLI_UInt i = 1; i < fcn.ctx.topo_order[0]; i++) {
        ADDLI_Node node = fcn.ctx.graph[fcn.ctx.topo_order[i]];
        grad_print(node);
    }

    return 0;
}
