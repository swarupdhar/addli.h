#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"

void print_var(ADDLI_Node var) {
    printf("<OP: %s>\n", ADDLI_OP_TO_STR[var.op]);
    printf("-------------[value]--------------------\n");
    for (uint64_t row = 0; row < var.nrows; row++) {
        printf("    ");
        for (uint64_t col = 0; col < var.ncols; col++) {
            printf(" %f ", var.value[row * var.ncols + col]);
        }
        printf("\n");
    }
    printf("-------------[grad]---------------------\n");
    for (uint64_t row = 0; row < var.nrows; row++) {
        printf("    ");
        for (uint64_t col = 0; col < var.ncols; col++) {
            printf(" %f ", var.grad[row * var.ncols + col]);
        }
        printf("\n");
    }
    printf("</OP: %s>\n", ADDLI_OP_TO_STR[var.op]);
}

int main(int argc, char **argv) {
    ADDLI_ComputeGraph ctx = { 0 };

    uint64_t x = ADDLI__Node_none(&ctx, 1, 3, false);
    uint64_t W = ADDLI__Node_none(&ctx, 3, 2, true);
    uint64_t xW = ADDLI__Node_mul(&ctx, x, W);
    uint64_t b = ADDLI__Node_none(&ctx, 1, 2, true);
    uint64_t xW_plus_b = ADDLI__Node_add(&ctx, xW, b);
    uint64_t relu = ADDLI__Node_relu(&ctx, xW_plus_b);

    uint64_t y = ADDLI__Node_none(&ctx, 1, 2, false);
    uint64_t loss = ADDLI__Node_mse(&ctx, relu, y);

    ADDLI_Node var_relu = ADDLI_ITON(ctx, relu);
    ADDLI_Node var_x = ADDLI_ITON(ctx, x);
    ADDLI_Node var_xW = ADDLI_ITON(ctx, xW);
    ADDLI_Node var_w = ADDLI_ITON(ctx, W);
    ADDLI_Node var_b = ADDLI_ITON(ctx, b);
    ADDLI_Node var_y = ADDLI_ITON(ctx, y);
    ADDLI_Node var_loss = ADDLI_ITON(ctx, loss);
    ADDLI_Node var_xW_plus_b = ADDLI_ITON(ctx, xW_plus_b);


    var_x.value[0] = 1.0f;
    var_x.value[1] = 0.0f;
    var_x.value[2] = 1.5f;

    var_b.value[0] = 3.0f;
    var_b.value[1] = -5.0f;

    for (uint64_t i = 0; i < var_w.nrows * var_w.ncols; i++) {
        var_w.value[i] = i;
    }


    uint64_t ordering[256] = { 0 };
    uint64_t n = ADDLI_topo_sort(ctx, loss, ordering);

    ADDLI_compute_forward(ctx, n, ordering);
    ADDLI_compute_backward(ctx, n, ordering);

    print_var(var_x);
    print_var(var_w);
    print_var(var_b);
    print_var(var_xW);
    print_var(var_xW_plus_b);
    print_var(var_relu);
    print_var(var_y);
    print_var(var_loss);



    return 0;
}
