#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#define ADDLI_ENABLE_CHECKS
#include "../addli.h"


void print_tensor(Addli_Context *ctx, Addli_TID t_id) {

    Addli_Tensor t = ctx->graph.items[t_id];
    Addli_USize nelems = 1;

    for (int d = 0; d < t.ndims; d++) {
        nelems *= t.sizes[d];
    }

    printf("t_id = %d, nelems = %d\n", t_id, nelems);

    Addli_Float *value = (t.type == ADDLI_TENSOR_PARAMETER) ?
                         &ctx->param_data.items[t.value] :
                         &ctx->op_data.items[t.value];

    printf("Values: @(%d) [", t.value);
    for (Addli_Offset i = 0; i < nelems; i++) {
        printf("%f ", value[i]);
    }
    printf("]\n");

    Addli_Float *grad = (t.type == ADDLI_TENSOR_PARAMETER) ?
                        &ctx->param_data.items[t.grad] :
                        &ctx->op_data.items[t.grad];

    printf("Grads: @(%d) [", t.grad);
    for (Addli_Offset i = 0; i < nelems; i++) {
        printf("%f ", grad[i]);
    }
    printf("]\n\n");

}


int main(int argc, char **argv) {
    Addli_Context ctx = { 0 };

    Addli_TID a = addli_tensor_ones(&ctx, 3, (Addli_Dim_Size[]) { 4, 1, 2 }, true);
    Addli_TID b = addli_tensor_zeros(&ctx, 3, (Addli_Dim_Size[]) { 4, 2, 2 }, true);

    Addli_TID a_plus_b = addli_tensor_add(&ctx, a, b);

    Addli_TID c = addli_tensor_ones(&ctx, 3, (Addli_Dim_Size[]) { 1, 2, 3 }, true);

    Addli_TID a_plus_b_mm_c = addli_tensor_matmul(&ctx, a_plus_b, c);


    addli_tensor_compute(&ctx, a_plus_b_mm_c);

    print_tensor(&ctx, a);
    print_tensor(&ctx, b);
    print_tensor(&ctx, c);
    print_tensor(&ctx, a_plus_b);
    print_tensor(&ctx, a_plus_b_mm_c);
}
