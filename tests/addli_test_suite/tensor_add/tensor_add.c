#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>

#define ADDLI_IMPLEMENTATION
#define ADDLI_ENABLE_CHECKS
#include "../../../addli.h"



int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Need to specify two file paths.\n");
        return -1;
    }

    Addli_Context ctx = { 0 };

    char *fp_a = argv[1];
    char *fp_b = argv[2];

    FILE *input_a = fopen(fp_a, "rb");

    if (!input_a) {
        perror("Cannot open input_a");
    }

    int nbytes_read = 0;
    uint32_t ndims;

    nbytes_read = fread(&ndims, sizeof(ndims), 1, input_a);
    if (!nbytes_read) {
        perror("Read error for ndims");
    }

    Addli_Dim_Size sizes[ADDLI_MAX_NUM_DIMS] = { 0 };
    Addli_USize nelems = 1;

    for (int d = 0; d < ndims; d++) {
        uint32_t dim_size = 0;
        nbytes_read = fread(&dim_size, sizeof(dim_size), 1, input_a);
        if (!nbytes_read){
            perror("Read error for dim sizes");
        }
        nelems *= dim_size;
        sizes[d] = (Addli_Dim_Size) dim_size;
    }

    Addli_Float *A_vals = (Addli_Float*) malloc(sizeof(*A_vals) * nelems);
    if (!A_vals) {
        perror("Couldn't alloc memory for float data");
        return -1;
    }

    nbytes_read = fread(A_vals, sizeof(*A_vals), nelems, input_a);
    if (!nbytes_read) {
        perror("Error reading float data for A_vals");
    }

    fclose(input_a);

    Addli_Tensor_ID A = addli_tensor_from_data(&ctx, nelems, A_vals, ndims, sizes);

    free(A_vals);

    FILE *input_b = fopen(fp_b, "rb");

    if (!input_b) {
        perror("Cannot open input_b");
    }

    nbytes_read = fread(&ndims, sizeof(ndims), 1, input_b);
    if (!nbytes_read) {
        perror("Read error for ndims");
    }

    nelems = 1;
    for (int d = 0; d < ndims; d++) {
        uint32_t dim_size = 0;
        nbytes_read = fread(&dim_size, sizeof(dim_size), 1, input_b);
        if (!nbytes_read){
            perror("Read error for dim sizes");
        }
        nelems *= dim_size;
        sizes[d] = (Addli_Dim_Size) dim_size;
    }

    Addli_Float *B_vals = (Addli_Float*) malloc(sizeof(*B_vals) * nelems);
    if(!B_vals) {
        fprintf(stderr, "Couldn't alloc data nelems=%d\n", nelems);
    }

    nbytes_read = fread(B_vals, sizeof(*B_vals), nelems, input_b);
    if (!nbytes_read) {
        perror("Error reading float data for B_vals");
    }

    Addli_Tensor_ID B = addli_tensor_from_data(&ctx, nelems, B_vals, ndims, sizes);

    Addli_Tensor tb = ctx.graph.items[B];

    fclose(input_b);


    Addli_Tensor_ID A_plus_B = addli_tensor_add(&ctx, A, B);

    addli_tensor_compute(&ctx, A_plus_B);

    Addli_Tensor t_plus = ctx.graph.items[A_plus_B];

    FILE *out = fopen("output.bin", "wb");
    if (!out) {
        perror("error in opening output file");
    }

    nelems = 1;
    ndims = t_plus.ndims;
    fwrite(&ndims, sizeof(ndims), 1, out);
    for (int d = 0; d < t_plus.ndims; d++) {
        uint32_t dim = (uint32_t) t_plus.sizes[d];
        nelems *= t_plus.sizes[d];
        fwrite(&dim, sizeof(dim), 1, out);
    }

    fwrite(&ctx.op_data.items[t_plus.value], sizeof(Addli_Float), nelems, out);

    fclose(out);

    return 0;
}



