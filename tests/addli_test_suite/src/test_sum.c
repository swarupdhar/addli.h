#define ADDLI_IMPLEMENTATION
#include "./utils.c"


void run_foward_and_backward_tests(char *input_a_path, char *input_b_path) {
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

    Addli__Panic("TODO");

cleanup:
    if (input_a_f) fclose(input_a_f);
    if (input_b_f) fclose(input_b_f);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Need to provide 2 binary input files containing tensor data.\n");
        return -1;
    }
    run_foward_and_backward_tests(argv[1], argv[2]);
    return 0;
}

