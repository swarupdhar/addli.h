#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"

void addli_print_tensor_data(Addli_Compute_Context ctx, Addli_Tensor_Index index) {
    Addli_Tensor t = ctx.graph.items[index];

    Addli_Offset num_values = 1;

    printf("<");
    for (Addli_Num_Dim_Int_Type d = 0; d < t.num_dims; d++) {
        printf(" %d ", t.dims[d]);
        if (d == t.num_dims - 1) printf(">\n");
        else printf(",");
        num_values *= t.dims[d];
    }

    Addli_Float *data_base = t.type == ADDLI_TENSOR_PARAMETER ?
                             &ctx.param_data.items[t.value] :
                             &ctx.op_data.items[t.value];

    for (Addli_Offset i = 0; i < num_values; i++) {
        printf(" %6.2f ", data_base[i]);
    }
    printf("\n");

}


int main(int argc, char **argv) {
    printf("sizeof(Addli_Tensor) = %zu\n", sizeof(Addli_Tensor));
    printf("sizeof(Addli_Tensor_Type) = %zu\n", sizeof(Addli_Tensor_Type));
    Addli_Compute_Context ctx = { 0 };

    Addli_Tensor_Index a = addli_zeros(&ctx, 2, (Addli_Dim_Size[]) { 1, 5 }, false);

    Addli_Tensor_Index b = addli_ones(&ctx, 3, (Addli_Dim_Size[]) { 6, 1, 5 }, true);

    Addli_Tensor_Index a_plus_b = addli_add(&ctx, a, b);

    Addli_Tensor_Index a_plus_b_elem_mul_b = addli_elem_mul(&ctx, a_plus_b, b);

    Addli_Tensor_Index c = addli_zeros(&ctx, 2, (Addli_Dim_Size[]) {5, 2}, true);

    Addli_Tensor_Index a_plus_b_elem_mul_b_matmul_c = addli_mat_mul(&ctx, a_plus_b_elem_mul_b, c);

    Addli_Tensor_Index relu = addli_relu(&ctx, a_plus_b_elem_mul_b_matmul_c);

    Addli_Tensor_Index sq = addli_pow_int(&ctx, relu, (int16_t) 2);

    Addli_Tensor_Index exp = addli_exp(&ctx, sq);

    addli_set_param_value(&ctx, a, (Addli_Float[]) {2.0, 2.0, 2.0, 2.0, 2.0});

    addli_compute_forward(&ctx, exp);

    addli_print_tensor_data(ctx, a);
    addli_print_tensor_data(ctx, b);
    addli_print_tensor_data(ctx, a_plus_b);
    addli_print_tensor_data(ctx, a_plus_b_elem_mul_b);
    addli_print_tensor_data(ctx, c);
    addli_print_tensor_data(ctx, a_plus_b_elem_mul_b_matmul_c);
    addli_print_tensor_data(ctx, relu);
    addli_print_tensor_data(ctx, sq);
    addli_print_tensor_data(ctx, exp);

    addli_print_graphviz(stdout, ctx);



    return 0;
}
