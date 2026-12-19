/**
 * Just a test of whether data was downloaded correctly or not
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t *load_npy_uint8(const char *path, size_t expected_elements) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen");
        return NULL;
    }

    uint8_t prefix[10];
    if (fread(prefix, 1, sizeof(prefix), fp) != sizeof(prefix)) {
        fprintf(stderr, "Failed to read .npy prefix\n");
        fclose(fp);
        return NULL;
    }

    /* Verify "\x93NUMPY" magic string and v1.0 header */
    if (memcmp(prefix, "\x93NUMPY", 6) != 0 || prefix[6] != 1) {
        fprintf(stderr, "Unsupported or invalid .npy file: %s\n", path);
        fclose(fp);
        return NULL;
    }

    /* Little-endian uint16 header length at bytes 8..9 */
    uint16_t header_len = (uint16_t)prefix[8] | ((uint16_t)prefix[9] << 8);

    /* Jump directly to the contiguous raw payload */
    if (fseek(fp, 10 + (long)header_len, SEEK_SET) != 0) {
        perror("fseek");
        fclose(fp);
        return NULL;
    }

    uint8_t *data = malloc(expected_elements);
    if (!data) {
        perror("malloc");
        fclose(fp);
        return NULL;
    }

    if (fread(data, 1, expected_elements, fp) != expected_elements) {
        fprintf(stderr, "Unexpected EOF reading payload from %s\n", path);
        free(data);
        fclose(fp);
        return NULL;
    }

    fclose(fp);
    return data;
}

int main(void) {
    const size_t N_TRAIN = 60000;
    const size_t IMG_SIZE = 28 * 28;

    uint8_t *x_train = load_npy_uint8("data/x_train.npy", N_TRAIN * IMG_SIZE);
    uint8_t *y_train = load_npy_uint8("data/y_train.npy", N_TRAIN);
    if (!x_train || !y_train) return 1;

    unsigned int n = 100;
    /* Example: print label and ASCII preview of the first training digit */
    printf("%d training label: %u\n", n, y_train[n]);
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            uint8_t px = x_train[n * IMG_SIZE + r * 28 + c];
            putchar(px > 128 ? '#' : (px > 32 ? '.' : ' '));
        }
        putchar('\n');
    }

    free(x_train);
    free(y_train);
    return 0;
}
