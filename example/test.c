#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#define ADDLI_ENABLE_CHECKS
#include "../addli.h"


void print_tensor(Addli_Context *ctx, Addli_TID t_id, char* label) {
    Addli_Tensor t = ctx->graph.items[t_id];
    Addli_USize nelems = 1;

    for (int d = 0; d < t.ndims; d++) {
        nelems *= t.sizes[d];
    }

    Addli_Float *value = (t.type == ADDLI_TENSOR_PARAMETER) ?
                         &ctx->param_data.items[t.value] :
                         &ctx->op_data.items[t.value];

    printf("<Tensor %s: (", label);

    for (int d = 0; d < t.ndims; d++) {
        printf("%d", t.sizes[d]);
        if (d < t.ndims - 1) printf(",");
        else printf(")>\n");
    }

    printf("Values: [");
    for (Addli_Offset i = 0; i < nelems; i++) {
        printf("%f", value[i]);
        if (i < nelems - 1) printf(" ");
        else printf("]\n");
    }

    Addli_Float *grad = (t.type == ADDLI_TENSOR_PARAMETER) ?
                        &ctx->param_data.items[t.grad] :
                        &ctx->op_data.items[t.grad];

    printf("Grads: [");
    for (Addli_Offset i = 0; i < nelems; i++) {
        printf("%f", grad[i]);
        if (i < nelems - 1) printf(" ");
        else printf("]\n");
    }
}

#define ADDLI_SPLAT_DIMS(...)                                                                      \
    (sizeof((Addli_Dim_Size[]) {__VA_ARGS__}) / sizeof((Addli_Dim_Size[]) {__VA_ARGS__}[0])),      \
    (Addli_Dim_Size[]) {__VA_ARGS__}

int main(int argc, char **argv) {
    Addli_Context ctx = { 0 };

    Addli_TID a = addli_tensor_ones(&ctx, ADDLI_SPLAT_DIMS(1, 1, 2), true);
    Addli_TID b = addli_tensor_zeros(&ctx, ADDLI_SPLAT_DIMS(1, 2, 2), true);

    Addli_TID a_plus_b = addli_tensor_add(&ctx, a, b);

    Addli_TID c = addli_tensor_ones(&ctx, ADDLI_SPLAT_DIMS(1, 2, 3), true);

    Addli_TID a_plus_b_mm_c = addli_tensor_matmul(&ctx, a_plus_b, c);

    Addli_TID d = addli_tensor_ones(&ctx, 0, (Addli_Dim_Size[]){0}, false);

    Addli_TID plus_d = addli_tensor_add(&ctx, a_plus_b_mm_c, d);

    Addli_TID ex = addli_tensor_exp(&ctx, plus_d);

    addli_tensor_compute(&ctx, ex);

    print_tensor(&ctx, a, "a");
    print_tensor(&ctx, b, "b");
    print_tensor(&ctx, c, "c");
    print_tensor(&ctx, d, "d");
    print_tensor(&ctx, a_plus_b, "a + b");
    print_tensor(&ctx, a_plus_b_mm_c, "(a + b) @ c");
    print_tensor(&ctx, plus_d, "((a + b) @ c) + d");
    print_tensor(&ctx, ex, "exp(((a + b) @ c) + d)");
}
