#include <stdint.h>

// One code per input, one scale per output, as in ex81.
void route(int rows, int n, int out, int limit, const double *input,
           const int8_t *codes, const double *scales, double *output) {
    for (int i = 0; i < rows; i++, input += n) {
        for (int j = 0; j < out; j++) {
            double bins[128] = {0};
            for (int k = 0; k < n; k++) {
                int b = codes[j*n+k];
                if (b > 0) bins[b] += input[k];
                if (b < 0) bins[-b] -= input[k];
            }
            double suffix = 0, sum = 0;
            for (int b = limit; b; b--) {
                suffix += bins[b];
                sum += suffix;
            }
            *output++ = sum * scales[j];
        }
    }
}
