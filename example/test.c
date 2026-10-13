#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"


int main(int argc, char **argv) {
    Addli_Compute_Context ctx = { 0 };

    Addli_Tensor_Index a = addli_zeros(&ctx, 2, (Addli_Dim_Size[]) { 1, 5 }, false);
    Addli_Tensor_Index b = addli_ones(&ctx, 3, (Addli_Dim_Size[]) { 6, 1, 5 }, false);

    Addli_Tensor_Index a_plus_b = addli_add(&ctx, a, b);

    Addli_Tensor t_aplusb = ctx.graph.items[a_plus_b];  

    Addli_Tensor_Index a_plus_b_elem_mul_b = addli_elem_mul(&ctx, a_plus_b, b);

    Addli_Tensor_Index c = addli_zeros(&ctx, 2, (Addli_Dim_Size[]) {5, 2}, false);

    Addli_Tensor_Index a_plus_b_elem_mul_b_matmul_c = addli_mat_mul(&ctx, a_plus_b_elem_mul_b, c);

    Addli_Tensor t_final = ctx.graph.items[a_plus_b_elem_mul_b_matmul_c];

    for (Addli_Num_Dim_Int_Type i = 0; i < t_final.num_dims; i++) {
        printf(" %d ", t_final.dims[i]);
    }
    printf("\n");

    addli_print_graphviz(stdout, ctx);

    return 0;
}
