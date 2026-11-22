#define ADDLI_IMPLEMENTATION
#include "../tester_utils.c"


void generate_forward_and_backward_results(char *input_a_path, char *input_b_path) {
    FILE *input_a_f = fopen(input_a_path, "rb");
    if (!input_a_f) {
        fprintf(stderr, "Error opening %s\n", input_a_path);
        return;
    }

    Addli_Context ctx = (Addli_Context){ 0 };

    Addli_Tensor_Shape A_shape = (Addli_Tensor_Shape) { 0 };
    uint32_t A_nelems = 0;
    Addli_Float *A_data = NULL;

    if (!read_tensor_data_from_bin_file(input_a_f,
                                        &A_shape.ndims,
                                        A_shape.sizes,
                                        &A_nelems,
                                        &A_data)) {
        goto cleanup;
    }


    FILE *input_b_f = fopen(input_b_path, "rb");
    if (!input_b_f) {
        fprintf(stderr, "Error opening %s\n", input_a_path);
        goto cleanup;
    }

    Addli_Tensor_Shape B_shape = (Addli_Tensor_Shape) { 0 };
    uint32_t B_nelems = 0;
    Addli_Float *B_data = NULL;

    if (!read_tensor_data_from_bin_file(input_b_f,
                                        &B_shape.ndims,
                                        B_shape.sizes,
                                        &B_nelems,
                                        &B_data)) {
        goto cleanup;
    }

    Addli_Tensor_Id A = addli_tensor_from_data(&ctx, A_nelems, A_data, A_shape, true);
    Addli_Tensor_Id B = addli_tensor_from_data(&ctx, B_nelems, B_data, B_shape, true);
    Addli_Tensor_Id C = addli_tensor_add(&ctx, A, B);

    Addli_Tensor t_c = ctx.graph.items[C];
    Addli_Tensor t_a = ctx.graph.items[C];
    Addli_Tensor t_b = ctx.graph.items[C];

    addli_tensor_compute(&ctx, C);

    uint32_t nelems = 1;
    for (int d = 0; d < t_c.ndims; d++) {
        nelems *= t_c.sizes[d];
    }

    t_c = ctx.graph.items[C];

    for (uint32_t i = 0; i < nelems; i++) {
        ctx.op_data.items[t_c.grad + i] = 1.0f;
    }

    addli_backward(&ctx);

    nelems = 1;
    for (int d = 0; d < t_a.ndims; d++) {
        nelems *= t_a.sizes[d];
    }

    printf("[");
    for (uint32_t i = 0; i < nelems; i++) {
        printf("%f", ctx.param_data.items[t_a.grad + i]);
        if (i < nelems - 1) printf(", ");
    }
    printf("]\n");


cleanup:
    if (input_a_f) {
        fclose(input_a_f);
    }
    if (input_b_f) {
        fclose(input_b_f);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Need to provide 2 binary input files containing tensor data.\n");
        return -1;
    }

    generate_forward_and_backward_results(argv[1], argv[2]);

    return 0;
}

