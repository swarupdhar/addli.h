#define ADDLI_IMPLEMENTATION
#include "./utils.c"


void run_foward_and_backward_tests(char *input_a_path, char *input_b_path, char *input_g_path) {
    Addli_Context ctx = (Addli_Context){ 0 };

    FILE *input_a_f = fopen(input_a_path, "rb");
    if (!input_a_f) {
        fprintf(stderr, "Error opening %s\n", input_a_path);
        return;
    }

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

    Addli_Tensor_Shape G_shape = (Addli_Tensor_Shape) { 0 };
    uint32_t G_nelems = 0;
    Addli_Float *G_data = NULL;

    FILE *input_g_f = fopen(input_g_path, "rb");
    if (!read_tensor_data_from_bin_file(input_g_f,
                                        &G_shape.ndims,
                                        G_shape.sizes,
                                        &G_nelems,
                                        &G_data)) {
        goto cleanup;
    }

    Addli_Tensor_Id A = addli_tensor_from_data(&ctx, A_nelems, A_data, A_shape, true);
    Addli_Tensor_Id B = addli_tensor_from_data(&ctx, B_nelems, B_data, B_shape, true);
    Addli_Tensor_Id C = addli_tensor_matmul(&ctx, A, B);

    addli_tensor_compute(&ctx, C);

    Addli_Tensor t_c = ctx.graph.items[C];
    Addli_Tensor t_a = ctx.graph.items[A];
    Addli_Tensor t_b = ctx.graph.items[B];

    uint32_t nelems = 1;
    for (int d = 0; d < t_c.ndims; d++) {
        nelems *= t_c.sizes[d];
    }

    FILE *out_value_f = fopen("output.bin", "wb");
    if (!out_value_f) goto cleanup;
    if (!write_tensor_to_bin_file(out_value_f,
                             t_c.ndims,
                             t_c.sizes,
                             nelems,
                             &ctx.op_data.items[t_c.value])) {
        fclose(out_value_f);
        goto cleanup;
    }

    for (uint32_t i = 0; i < G_nelems; i++) {
        ctx.op_data.items[t_c.grad + i] = G_data[i];
    }

    addli_backward(&ctx);

    nelems = 1;
    for (int d = 0; d < t_a.ndims; d++) {
        nelems *= t_a.sizes[d];
    }

    FILE *out_grad_f = fopen("a_grad.bin", "wb");
    if (!out_grad_f) goto cleanup;
    if (!write_tensor_to_bin_file(out_grad_f,
                                  t_a.ndims,
                                  t_a.sizes,
                                  nelems,
                                  &ctx.param_data.items[t_a.grad])) {
        fclose(out_grad_f);
        goto cleanup;
    }
    fclose(out_grad_f);

    nelems = 1;
    for (int d = 0; d < t_b.ndims; d++) {
        nelems *= t_b.sizes[d];
    }

    out_grad_f = fopen("b_grad.bin", "wb");
    if (!out_grad_f) goto cleanup;
    if (!write_tensor_to_bin_file(out_grad_f,
                                  t_b.ndims,
                                  t_b.sizes,
                                  nelems,
                                  &ctx.param_data.items[t_b.grad])) {
        fclose(out_grad_f);
        goto cleanup;
    }
    fclose(out_grad_f);


cleanup:
    if (input_a_f) fclose(input_a_f);
    if (input_b_f) fclose(input_b_f);
    if (input_g_f) fclose(input_g_f);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Need to provide 2 binary input files containing tensor data.\n");
        return -1;
    }
    run_foward_and_backward_tests(argv[1], argv[2], argv[3]);
    return 0;
}
