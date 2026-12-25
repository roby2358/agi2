// Use the simulator's private kernels and calibrated tables in one translation unit.
#define DAUGHTER_DENSE_REFERENCE
#include "daughter.c"
#include <stdint.h>

enum { ROLES = 3, MAX_LEVEL = 63 };
typedef struct {
    uint8_t role[D];
    int8_t code[D][D];
    double scale[D][ROLES];
} Program;

static void receive(void *dst, size_t bytes) {
    if (fread(dst, 1, bytes, stdin) != bytes) exit(2);
}

static void send_data(const void *src, size_t bytes) {
    if (fwrite(src, 1, bytes, stdout) != bytes) exit(3);
}

// P partitions inputs. O routes signed contributions to magnitude bins.
// M sums suffixes so bin b counts b times. N scales and merges the three paths.
static void execute(Row out, const Row act, const Program *p, int level) {
    for (int i = 0; i < D; i++) {
        double bins[ROLES][MAX_LEVEL + 1] = {{0}};
        for (int j = 0; j < D; j++) {
            int c = p->code[i][j];
            if (c) bins[p->role[j]][abs(c)] += c > 0 ? act[j] : -act[j];
        }
        out[i] = 0;
        for (int g = 0; g < ROLES; g++) {
            double suffix = 0, total = 0;
            for (int b = level; b > 0; b--) {
                suffix += bins[g][b];
                total += suffix;
            }
            out[i] += p->scale[i][g] * total;
        }
    }
}

static void activations(Row act, int t) {
    // first_layer leaves its normalized pre-MLP input in h.
    linear(act, w_layers_0_first, h[t]);
    for (int j = 0; j < D; j++) act[j] = fmax(act[j], 0);
}

static void product(Row out, const Row in, const double *w, const Program *p, int level) {
    if (p) execute(out, in, p, level);
    else linear(out, w, in);
}

static void block(int n, const double *a, const double *b, const Program *first,
                  const Program *second, int level) {
    for (int t = 0; t < n; t++) {
        Row act, result;
        for (int j = 0; j < D; j++) x[t][j] += add[t][j];
        normalize(h[t], x[t]);
        product(act, h[t], a, first, level);
        for (int j = 0; j < D; j++) act[j] = fmax(act[j], 0);
        product(result, act, b, second, level);
        for (int j = 0; j < D; j++) x[t][j] += result[j];
    }
}

static void simulate(int n, const Program *p, int level, int all) {
    for (int t = 0; t < n; t++) memcpy(x[t], embed[ids[t]], sizeof(Row));
    clear_attention(n, 0);
    table_head(n, 0, 0, w_position_0);
    table_head(n, 0, 1, w_position_1);
    block(n, w_layers_0_first, w_layers_0_second, all ? p+1 : NULL, p, level);
    clear_attention(n, 0);
    for (int i = 0; i < 2; i++) context_head(n, 0, i);
    block(n, w_layers_1_first, w_layers_1_second, all ? p+2 : NULL, all ? p+3 : NULL, level);
    prepare_features(n, 0);
    predict(n, 0, BOTH_RULES, w_bias, w_pointer_q, w_pointer_k, w_position_2);
}

int main(void) {
    daughter_init();
    mode = DISCRETE;
    send_data(w_layers_0_second, sizeof w_layers_0_second);
    send_data(w_layers_0_first, sizeof w_layers_0_first);
    send_data(w_layers_1_first, sizeof w_layers_1_first);
    send_data(w_layers_1_second, sizeof w_layers_1_second);
    fflush(stdout);
    int level, n, count;
    while (fread(&level, sizeof level, 1, stdin) == 1) {
        Program p[4];
        int all = level >= 100;
        if (all) level -= 100;
        receive(&count, sizeof count);
        receive(&n, sizeof n);
        if (n < 1 || n > T || level < -2 || level > MAX_LEVEL || count < 1) return 4;
        if (level > 0) {
            for (int k = 0; k < (all ? 4 : 1); k++) {
                receive(&p[k], sizeof p[k]);
                for (int j = 0; j < D; j++)
                    if (p[k].role[j] >= ROLES) return 5;
                for (int i = 0; i < D; i++)
                    for (int j = 0; j < D; j++)
                        if (abs(p[k].code[i][j]) > level) return 6;
            }
            prepare_pointer(w_pointer_q, w_pointer_k, w_position_2);
        }
        for (int r = 0; r < count; r++) {
            receive(ids, n * sizeof *ids);
            for (int t = 0; t < n; t++) if (ids[t] < 0 || ids[t] >= V) return 7;
            if (level == -1) {
                Row act;
                first_layer(n, 0);
                activations(act, n - 1);
                send_data(act, sizeof act);
                continue;
            }
            if (level == -2) mode = EXACT;
            if (level <= 0) forward(n, 0);
            else simulate(n, p, level, all);
            mode = DISCRETE;
            send_data(lp, n * sizeof *lp);
        }
        fflush(stdout);
    }
    return 0;
}
