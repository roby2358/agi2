// Included after the exact simulator with two intervention switches.
#include <stdint.h>
static uint64_t state;
static double gumbel(void) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return -log(-log(((z >> 12) + .5) * 0x1p-52));
}

int main(int argc, char **argv) {
    daughter_init();
    mode = EXACT;
    int index = atoi(argv[1]);
    for (int trial = 0; trial <= 32; trial++) {
        for (arm = 0; arm < 4; arm++) {
            state = 987654321 + 33 * index + trial;
            int begin = 0, n = 1;
            ids[0] = 0;
            for (int t = 2; t < argc; t++)
                n = push(n, atoi(argv[t]), &begin);
            begin = 0;
            for (int t = argc - 2; t < 256; t++) {
                forward(n, begin);
                double high = -INFINITY;
                unsigned short best = 0;
                for (int j = 0; j < V; j++) {
                    double s = lp[n-1][j] / .85 + (trial ? gumbel() : 0);
                    if (j != 1 && s > high) {
                        high = s;
                        best = j;
                    }
                }
                fwrite(&best, 2, 1, stdout);
                n = push(n, best, &begin);
            }
        }
    }
}
