#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#define ADDLI_ENABLE_CHECKS
#include "../addli.h"


void print_tensor(Addli_Context *ctx, Addli_Tensor_ID t_id, char* label) {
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
    }
    printf(")>\n");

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

    ADDLI_BEGIN(&ctx);
    {
        Addli_Tensor_ID a = ADDLI_ONES(true, 1, 1, 2);
        Addli_Tensor_ID b = ADDLI_ZEROS(true, 1, 2, 2);

        Addli_Tensor_ID a_plus_b = ADDLI_ADD(a, b);

        Addli_Tensor_ID c = ADDLI_ONES(true, 1, 2, 3);

        Addli_Tensor_ID a_plus_b_mm_c = ADDLI_MATMUL(a_plus_b, c);

        Addli_Tensor_ID d = ADDLI_SCALAR_ONE(false);

        Addli_Tensor_ID plus_d = ADDLI_ADD(a_plus_b_mm_c, d);

        Addli_Tensor_ID ex = ADDLI_EXP(plus_d);

        ADDLI_COMPUTE(ex);
    }
    ADDLI_END();

    Addli_Context c2 = {0};

    ADDLI_WITH_CTX(&c2, {
        Addli_Tensor_ID a = ADDLI_ONES(true, 1, 1, 2);
        Addli_Tensor_ID b = ADDLI_ZEROS(true, 1, 2, 2);

        Addli_Tensor_ID a_plus_b = ADDLI_ADD(a, b);

        Addli_Tensor_ID c = ADDLI_ONES(true, 1, 2, 3);

        Addli_Tensor_ID a_plus_b_mm_c = ADDLI_MATMUL(a_plus_b, c);

        Addli_Tensor_ID d = ADDLI_SCALAR_ONE(false);

        Addli_Tensor_ID plus_d = ADDLI_ADD(a_plus_b_mm_c, d);

        Addli_Tensor_ID ex = ADDLI_EXP(plus_d);

        ADDLI_COMPUTE(ex);

        print_tensor(&c2, a, "a");
        print_tensor(&c2, b, "b");
        print_tensor(&c2, c, "c");
        print_tensor(&c2, d, "d");
        print_tensor(&c2, a_plus_b, "a + b");
        print_tensor(&c2, a_plus_b_mm_c, "(a + b) @ c");
        print_tensor(&c2, plus_d, "((a + b) @ c) + d");
        print_tensor(&c2, ex, "exp(((a + b) @ c) + d)");
    });

    // print_tensor(&ctx, a, "a");
    // print_tensor(&ctx, b, "b");
    // print_tensor(&ctx, c, "c");
    // print_tensor(&ctx, d, "d");
    // print_tensor(&ctx, a_plus_b, "a + b");
    // print_tensor(&ctx, a_plus_b_mm_c, "(a + b) @ c");
    // print_tensor(&ctx, plus_d, "((a + b) @ c) + d");
    // print_tensor(&ctx, ex, "exp(((a + b) @ c) + d)");
}
