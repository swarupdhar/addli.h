#include <stdint.h>
#include <ctype.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ADDLI_IMPLEMENTATION
#include "../../addli.h"



/**
 * We know that the mnist dataset is given in unsigned bytes. So, we ignore the
 * 'descr' part of the header as well as 'fortran_order' and go straight to the
 * shape and parse that as a `Addli_Tensor_Shape`
 */
bool parse_npy_header_shape(Addli_Tensor_Shape *shape, const char *header_str) {
    const char *cursor = strstr(header_str, "'shape'");
    if (!cursor) return false;

    cursor += 7;
    if (*cursor == 0) return false;


    while (*cursor != '(' && *cursor != '\0') cursor++;

    int d = 0;

    while (*cursor && *cursor != ')') {
        if (isdigit((int) *cursor)) {
            shape->sizes[d] *= 10;
            shape->sizes[d] += (*cursor) - '0';
        }
        else if (*cursor == ',') {
            d++;
        }

        cursor++;
    }

    if (d > 1) {
        shape->ndims = d + 1;
    }
    else {
        shape->ndims = d;
    }

    return *cursor == ')';
}

bool load_u8_from_npy_file(const char *path, Addli_Tensor_Shape *shape, uint8_t **data) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror("Cannot open file");
        goto bail;
    }

    // Check the magic bytes \x93NUMPY to check it is indeed a numpy file
    uint8_t magic_bytes[6];

    if (fread(magic_bytes, sizeof(*magic_bytes), sizeof(magic_bytes), f) != 6) {
        perror("Couldn't read magic string at beginning of file");
        goto bail;
    }

    if (memcmp(magic_bytes, "\x93NUMPY", 6) != 0) {
        fprintf(stderr, "Error: not a valid numpy file.\n");
        goto bail;
    }

    // read the two byte version
    uint8_t version[2];
    if (fread(version, sizeof(*version), sizeof(version), f) != 2) {
        perror("Couldn't read numpy file header.");
        goto bail;
    }

    // read the header length based on the version
    // according to google version 1.x has 2 byte headers and version 2.x has 4
    // byte headers
    uint32_t header_len = 0;
    if (version[0] == 1) {
        if (fread(&header_len, sizeof(uint16_t), 1, f) != 1) {
            perror("Couldn't read header length");
            goto bail;
        }
    }
    else if (version[0] == 2) {
        if (fread(&header_len, sizeof(uint32_t), 1, f) != 1) {
            perror("Couldn't read header length");
            goto bail;
        }
    }
    else {
        fprintf(stderr, "Unknown version number\n");
        goto bail;
    }

    // Read the header: assume we won't have more than a kibibyte of header
    // data for mnist
    if (header_len >= 1024) {
        fprintf(stderr, "Unexpectedly large header for mnist data");
        goto bail;
    }

    char header_data[1024];
    if (fread(header_data, 1, header_len, f) != header_len) {
        fprintf(stderr, "Error in reading header\n");
        goto bail;
    }
    header_data[header_len] = '\0';

    if (!parse_npy_header_shape(shape, header_data)) {
        fprintf(stderr, "Error in parsing the header data\n");
        goto bail;
    }

    uint32_t nelems = 1;

    for (int d = 0; d < shape->ndims; d++) {
        nelems *= shape->sizes[d];
    }

    uint8_t *npy_data = (unsigned char*) malloc(sizeof(uint8_t) * nelems);
    if (fread(npy_data, sizeof(*npy_data), nelems, f) != nelems) {
        perror("Couldn't read all elements from numpy file");
        goto bail;
    }

    *data = npy_data;

    fclose(f);
    return true;
bail:
    if (f) fclose(f);
    return false;
}


#define USAGE "%s <path to x_train npy file> <path to y_train npy file>"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, USAGE, argv[0]);
        exit(EXIT_FAILURE);
    };

    Addli_Context ctx = { 0 };

    Addli_Tensor_Shape x_train_shape = { 0 };
    uint8_t *x_train_data_raw;

    if (!load_u8_from_npy_file(argv[1], &x_train_shape, &x_train_data_raw)) {
        fprintf(stderr, "Couldn't load mnist x train data\n");
        exit(EXIT_FAILURE);
    }

    uint32_t nelems = 1;
    for (int d = 0; d < x_train_shape.ndims; d++) {
        nelems *= x_train_shape.sizes[d];
    }

    // convert from 0 - 255 uint8_t values to 0 - 1.0 floating values
    Addli_Float *x_train_data = (Addli_Float*) calloc(sizeof(Addli_Float), nelems);

    for (uint32_t i = 0; i < nelems; i++) {
        x_train_data[i] = (Addli_Float) x_train_data_raw[i] / 255.0;
    }

    Addli_Tensor_Id x_train = addli_tensor_from_data(&ctx,
                                                     nelems,
                                                     x_train_data,
                                                     x_train_shape,
                                                     false);
    free(x_train_data);
    free(x_train_data_raw);
    x_train_data = NULL;
    x_train_data_raw = NULL;

    Addli_Tensor_Shape y_train_shape = { 0 };
    uint8_t *y_train_data_raw;

    if (!load_u8_from_npy_file(argv[2], &y_train_shape, &y_train_data_raw)) {
        fprintf(stderr, "Couldn't load mnist y train data\n");
        exit(EXIT_FAILURE);
    }

    nelems = 1;
    for (int d = 0; d < y_train_shape.ndims; d++) {
        nelems *= y_train_shape.sizes[d];
    }

    Addli_Tensor_Id y_train = addli_tensor_zeros(&ctx,
                                                 (Addli_Tensor_Shape) {
                                                    .ndims = 2,
                                                    .sizes = { y_train_shape.sizes[0], 10 }},
                                                 false);
    for (uint32_t i = 0; i < nelems; i++) {
        ctx.param_data.items[ctx.graph.items[y_train].value +
                             (i * 10) +
                             y_train_data_raw[i]] = 1.0;
    }

    const uint16_t batch_size = 100;
    const uint16_t hidden_dim = 64;
    const uint16_t in_dim = 28 * 28;
    const uint16_t out_dim = 10;
    const uint32_t num_epochs = 100;
    const Addli_Float learning_rate = 0.00000001;

    Addli_Tensor t_x = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { batch_size, in_dim },
        .parents = { 0, 0 },
        .type = Addli_Tensor_Parameter,
        .requires_grad = false,
        .ndims = 2
    };

    Addli_Tensor_Id x = addli__push_tensor(&ctx.graph, t_x);

    Addli_Tensor t_y = (Addli_Tensor) {
        .value = 0,
        .grad = 0,
        .sizes = { batch_size, 10 },
        .parents = { 0, 0 },
        .type = Addli_Tensor_Parameter,
        .requires_grad = false,
        .ndims = 2
    };

    Addli_Tensor_Id y = addli__push_tensor(&ctx.graph, t_y);


    Addli_Tensor_Id w1 = addli_tensor_ones(&ctx,
                                           (Addli_Tensor_Shape) {
                                                .ndims = 2,
                                                .sizes = { in_dim, hidden_dim }},
                                           true);
    Addli_Tensor_Id b1 = addli_tensor_ones(&ctx,
                                           (Addli_Tensor_Shape) {
                                                .ndims = 2,
                                                .sizes = { 1, hidden_dim }},
                                           true);

    
    Addli_Tensor_Id layer1 = addli_tensor_relu(&ctx, addli_tensor_add(&ctx,
                                                                      addli_tensor_matmul(&ctx,
                                                                                          x,
                                                                                          w1),
                                                                      b1));

    Addli_Tensor_Id w2 = addli_tensor_ones(&ctx,
                                           (Addli_Tensor_Shape) {
                                                .ndims = 2,
                                                .sizes = { hidden_dim, out_dim }},
                                           true);
    Addli_Tensor_Id b2 = addli_tensor_ones(&ctx,
                                           (Addli_Tensor_Shape) {
                                                .ndims = 2,
                                                .sizes = { 1, out_dim }},
                                           true);

    Addli_Tensor_Id out = addli_tensor_add(&ctx, addli_tensor_matmul(&ctx, layer1, w2), b2);

    Addli_Tensor_Id loss = addli_tensor_sum(&ctx,
                                            addli_tensor_pow(&ctx,
                                                             addli_tensor_sub(&ctx,
                                                                              y,
                                                                              out),
                                                             (int16_t) 2),
                                            0,
                                            NULL,
                                            false);

    ctx.graph.items[x].value = ctx.graph.items[x_train].value + (0 * in_dim);
    ctx.graph.items[y].value = ctx.graph.items[y_train].value + (0 * out_dim);
    addli_tensor_compute(&ctx, loss);
    printf("Initial loss: %f\n", ctx.op_data.items[ctx.graph.items[loss].value]);


    for (int epoch = 0; epoch < num_epochs; epoch++) {
        Addli_Float epoch_loss = 0.0;

        for (int i = 0; i < x_train_shape.sizes[0]; i += batch_size) {
            ctx.graph.items[x].value = ctx.graph.items[x_train].value + (i * in_dim);
            ctx.graph.items[y].value = ctx.graph.items[y_train].value + (i * out_dim);
            addli_tensor_compute(&ctx, loss);
            addli_backward(&ctx);

            for (uint32_t k = 0; k < in_dim * hidden_dim; k++) {
                ctx.param_data.items[ctx.graph.items[w1].value + k] -=
                    learning_rate * ctx.param_data.items[ctx.graph.items[w1].grad + k];
                ctx.param_data.items[ctx.graph.items[w1].grad + k] = 0.0;
            }

            for (uint32_t k = 0; k < 1 * hidden_dim; k++) {
                ctx.param_data.items[ctx.graph.items[b1].value + k] -=
                    learning_rate * ctx.param_data.items[ctx.graph.items[b1].grad + k];
                ctx.param_data.items[ctx.graph.items[b1].grad + k] = 0.0;
            }

            for (uint32_t k = 0; k < hidden_dim * out_dim; k++) {
                ctx.param_data.items[ctx.graph.items[w2].value + k] -=
                    learning_rate * ctx.param_data.items[ctx.graph.items[w2].grad + k];
                ctx.param_data.items[ctx.graph.items[w2].grad + k] = 0.0;
            }

            for (uint32_t k = 0; k < 1 * out_dim; k++) {
                ctx.param_data.items[ctx.graph.items[b2].value + k] -=
                    learning_rate * ctx.param_data.items[ctx.graph.items[b2].grad + k];
                ctx.param_data.items[ctx.graph.items[b2].grad + k] = 0.0;
            }

            epoch_loss += ctx.op_data.items[ctx.graph.items[loss].value];
        }
        if (epoch % 10 == 0) printf("Epoch %d / %d | Total loss: %8.4f\n",
                                    epoch + 1,
                                    num_epochs,
                                    epoch_loss);
    }

    printf("Epoch %d / %d | Total loss: %8.4f\n",
           num_epochs,
           num_epochs,
           ctx.op_data.items[ctx.graph.items[loss].value]);


    return 0;
}
