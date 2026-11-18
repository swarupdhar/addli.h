#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#define ADDLI_ENABLE_CHECKS
#include "../addli.h"


void print_tensor(Addli_Context *ctx, Addli_Tensor_Id t_id, char* label) {
    Addli_Tensor t = ctx->graph.items[t_id];
    uint32_t nelems = 1;

    for (int d = 0; d < t.ndims; d++) {
        nelems *= t.sizes[d];
    }

    Addli_Float *value = (t.type == Addli_Tensor_Parameter) ?
                         &ctx->param_data.items[t.value] :
                         &ctx->op_data.items[t.value];

    printf("<Tensor %s: (", label);

    for (int d = 0; d < t.ndims; d++) {
        printf("%d", t.sizes[d]);
        if (d < t.ndims - 1) printf(",");
    }
    printf(")>\n");

    printf("Values: [");
    for (uint32_t i = 0; i < nelems; i++) {
        printf("%f", value[i]);
        if (i < nelems - 1) printf(" ");
        else printf("]\n");
    }

    Addli_Float *grad = (t.type == Addli_Tensor_Parameter) ?
                        &ctx->param_data.items[t.grad] :
                        &ctx->op_data.items[t.grad];

    printf("Grads: [");
    for (uint32_t i = 0; i < nelems; i++) {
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

    // print_tensor(&ctx, a, "a");
    // print_tensor(&ctx, b, "b");
    // print_tensor(&ctx, c, "c");
    // print_tensor(&ctx, d, "d");
    // print_tensor(&ctx, a_plus_b, "a + b");
    // print_tensor(&ctx, a_plus_b_mm_c, "(a + b) @ c");
    // print_tensor(&ctx, plus_d, "((a + b) @ c) + d");
    // print_tensor(&ctx, ex, "exp(((a + b) @ c) + d)");
}
