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

    addli_print_graphviz(stdout, ctx);

    return 0;
}
