#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include "../../../addli.h"



bool read_tensor_data_from_bin_file(FILE *f,
                                    int *ndims,
                                    uint16_t *sizes,
                                    uint32_t *n,
                                    Addli_Float **data) {
    if (!f) {
        fprintf(stderr, "Cannot pass a null FILE\n");
        return false;
    }

    if (!fread(ndims, sizeof(*ndims), 1, f)) {
        if (feof(f)) {
            fprintf(stderr, "Unexpected EOF\n");
            return false;
        }
        if (ferror(f)) {
            perror("File error while reading ndims");
            return false;
        }
    }

    if (*ndims > ADDLI_MAX_NUM_DIMS) {
        fprintf(stderr,
                "Something is wrong with reading ndims. Got ndims=%d\n",
                *ndims);
        return false;
    }

    if (!fread(sizes, sizeof(*sizes), *ndims, f)) {
        if (feof(f)) {
            fprintf(stderr, "Unexpected EOF\n");
            return false;
        }
        if (ferror(f)) {
            perror("File error while reading sizes");
            return false;
        }
    }

    uint32_t nelems = 1;
    for (int d = 0; d < *ndims; d++) {
        nelems *= sizes[d];
    }
    *n = nelems;

    Addli_Float *values = Addli_Calloc(sizeof(Addli_Float), nelems);

    if(!fread(values, sizeof(*values), nelems, f)) {
        if (ferror(f)) {
            perror("File error while reading sizes");
            return false;
        }
    }

    *data = values;

    return true;
}

bool write_tensor_to_bin_file(FILE *f,
                              const int ndims,
                              const uint16_t sizes[static restrict ndims],
                              const uint32_t nelems,
                              const Addli_Float data[static restrict nelems]) {
    if (!f) {
        fprintf(stderr, "Cannot pass a null FILE\n");
        return false;
    }

    if(!fwrite(&ndims, sizeof(ndims), 1, f)) {
        fprintf(stderr, "Error in writing ndims to file\n");
        return false;
    }

    if(!fwrite(sizes, sizeof(*sizes), ndims, f)) {
        fprintf(stderr, "Error in writing sizes to file\n");
        return false;
    }

    if(!fwrite(data, sizeof(*data), nelems, f)) {
        fprintf(stderr, "Error in writing data to file\n");
        return false;
    }

    return true;
}
