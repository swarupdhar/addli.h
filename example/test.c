#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"


#define RELU(a) ADDLI_Context__push_relu(&ctx, (a))
#define ADD(a, b) ADDLI_Context__push_add(&ctx, (a), (b))
#define MUL(a, b) ADDLI_Context__push_mul(&ctx, (a), (b))
#define MAT(nrow, ncol, grad) ADDLI_Context__push_none(&ctx, (nrow), (ncol), (grad))
#define VEC(n, grad) ADDLI_Context__push_none(&ctx, 1, (n), (grad))


int main(int argc, char **argv) {
    ADDLI_Context ctx = { 0 };

    ADDLI_Index x = VEC(3, false);
    ADDLI_Index b = VEC(3, true);
    ADDLI_Index w = MAT(3, 3, true);
    ADDLI_Index relu = RELU(ADD(MUL(x, w), b));

    ADD(x, relu);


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

    ADDLI_Index topo_order[ctx.pos];
    ADDLI_UInt n = ADDLI_topo_sort(ctx, ctx.pos - 1, topo_order);


    for (ADDLI_UInt i = 0; i < n; i++) {
        ADDLI_Node node = ctx.graph[topo_order[i]];

        printf(" [%d]%s(%d, %d) ",
               topo_order[i],
               ADDLI_OP_TO_STR[node.op],
               node.parents[0],
               node.parents[1]);
        if (i != n - 1) {
            printf("<--");
        }
    }
    printf("\n");


    ADDLI_Context_init_value_and_grads(&ctx, n, topo_order);
    // ADDLI_Context_init_scratch_buffer(&ctx);

    return 0;
}
