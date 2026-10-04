#include <stdio.h>

#define ADDLI_IMPLEMENTATION
#include "../addli.h"


int main(int argc, char **argv) {
    Addli_Node_Array arr = { 0 };

    Addli_Node_Offset a = addli_push_node(&arr, (Addli_Node) { 0 });
    Addli_Node_Offset b = addli_push_node(&arr, (Addli_Node) { 0 });
    Addli_Node_Offset c = addli_push_node(&arr,
            (Addli_Node) { .parents = {a, b}, .type = ADDLI_NODE_ADD });
    Addli_Node_Offset d = addli_push_node(&arr,
            (Addli_Node) { .parents = {c, a}, .type = ADDLI_NODE_ADD });
    Addli_Node_Offset e = addli_push_node(&arr,
            (Addli_Node) { .parents = {d, c}, .type = ADDLI_NODE_MAT_MUL });

    Addli_Node_Offset sorted_list[e];
    Addli_Node_Offset num_sorted = addli_topo_sort(&arr, e, sorted_list);


    for (Addli_Node_Offset i = 0; i < arr.pos; i++) {
        printf("[%d] (%s)\n", i, ADDLI_NODE_TYPE_AS_STR[arr.items[i].type]);
    }

    for (Addli_Node_Offset i = 0; i < num_sorted; i++) {
        printf("[%d] ", sorted_list[i]);
        if (i < num_sorted - 1) printf("->");
        else printf("\n");
    }

    return 0;
}
