// Daughter step 400. Recompute the entire causal window on every step.
#include <math.h>

#include "build/model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 128, T = 128, V = 384 };
typedef double Row[D];
typedef double Four __attribute__((vector_size(32)));
static Row embed[V], readout[V], x[T], h[T], add[T], k[T], v[T];
static int ids[T];
static double lp[T][V];

static double dot(const double *a, const double *b) {
    Four sum = {0};
    for (int i = 0; i < D; i += 4) {
        Four u, w;
        memcpy(&u, a + i, sizeof u);
        memcpy(&w, b + i, sizeof w);
        sum += u * w;
    }
    return sum[0] + sum[1] + sum[2] + sum[3];
}

static void linear(double *out, const double *matrix, const double *in) {
    for (int i = 0; i < D; i++)
        out[i] = dot(matrix + i * D, in);
}

static void normalize(double *out, const double *in) {
    double scale = sqrt(dot(in, in) / D + 1e-6);
    for (int i = 0; i < D; i++)
        out[i] = in[i] / scale;
}

static void softmax(double *a, int n) {
    double max = a[0], total = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > max)
            max = a[i];
    for (int i = 0; i < n; i++)
        total += (a[i] = exp(a[i] - max));
    for (int i = 0; i < n; i++)
        a[i] /= total;
}

static void embeddings(Row *table, const double *word, const double *meaning) {
    for (int c = 0; c < V; c++) {
        Row desc;
        for (int j = 0; j < D; j++)
            desc[j] = descriptors[j * V + c];
        linear(table[c], meaning, desc);
        for (int j = 0; j < D; j++)
            table[c][j] += word[j * V + c];
    }
}

// The first half of each key belongs to the previous position.
static void scores(double *out, int t, const double *q, const double *key, const double *pos) {
    Row query;
    linear(query, q, h[t]);
    linear(k[t], key, h[t]);
    for (int j = 0; j <= t; j++) {
        Row pair = {0};
        if (j)
            memcpy(pair, k[j - 1], sizeof(Row) / 2);
        memcpy(pair + D / 2, k[j] + D / 2, sizeof(Row) / 2);
        out[j] = dot(query, pair) / sqrt(D) + pos[t * T + j];
    }
}

static void head(int n, const double *q, const double *key, const double *value,
                 const double *output, const double *pos) {
    for (int t = 0; t < n; t++) {
        Row a, mix = {0}, result;
        scores(a, t, q, key, pos);
        softmax(a, t + 1);
        linear(v[t], value, h[t]);
        for (int j = 0; j <= t; j++)
            for (int i = 0; i < D; i++)
                mix[i] += a[j] * v[j][i];
        linear(result, output, mix);
        for (int i = 0; i < D; i++)
            add[t][i] += result[i];
    }
}

static void feedforward(int n, const double *first, const double *second) {
    for (int t = 0; t < n; t++) {
        Row act, result;
        for (int i = 0; i < D; i++)
            x[t][i] += add[t][i];
        normalize(h[t], x[t]);
        linear(act, first, h[t]);
        for (int i = 0; i < D; i++)
            if (act[i] < 0)
                act[i] = 0;
        linear(result, second, act);
        for (int i = 0; i < D; i++)
            x[t][i] += result[i];
    }
}

static void prepare_attention(int n) {
    memset(add, 0, sizeof add);
    for (int t = 0; t < n; t++)
        normalize(h[t], x[t]);
}

#define HEAD(name, pos) head(n, name##_q, name##_k, name##_v, name##_o, pos)
static void forward(int n) {
    for (int t = 0; t < n; t++)
        memcpy(x[t], embed[ids[t]], sizeof(Row));
    prepare_attention(n);
    HEAD(layers_0_heads_0, position_0);
    HEAD(layers_0_heads_1, position_1);
    feedforward(n, layers_0_first, layers_0_second);
    prepare_attention(n);
    HEAD(layers_1_heads_0, position_0);
    HEAD(layers_1_heads_1, position_1);
    feedforward(n, layers_1_first, layers_1_second);
    for (int t = 0; t < n; t++) {
        double both[V + T], copied[V] = {0};
        normalize(h[t], x[t]);
        for (int i = 0; i < V; i++)
            both[i] = dot(h[t], readout[i]) + bias[t * V + i];
        scores(both + V, t, pointer_q, pointer_k, position_2);
        softmax(both, V + t + 1);
        for (int j = 0; j <= t; j++)
            copied[ids[j]] += both[V + j];
        for (int i = 0; i < V; i++)
            lp[t][i] = log(both[i] + copied[i]);
    }
}

static int push(int n, int id) {
    if (n == T) {
        memmove(ids, ids + T / 2, sizeof(ids) / 2);
        n = T / 2;
    }
    ids[n] = id;
    return n + 1;
}

static int encode(const char *s) {
    int n = 0;
    while (*s) {
        const char *start = s++;
        while ((*s & 0xc0) == 0x80)
            s++;
        size_t len = s - start;
        int id = 1;
        for (int i = 0; i < V; i++)
            if (strlen(vocab[i]) == len && !memcmp(start, vocab[i], len)) {
                id = i;
                break;
            }
        n = push(n, id);
    }
    return n;
}

static int sample(double *logp) {
    logp[1] = -INFINITY;
    for (int i = 0; i < V; i++)
        logp[i] /= 0.85;
    softmax(logp, V);
    double u = rand() / (RAND_MAX + 1.0);
    for (int i = 0; i < V; i++)
        if ((u -= logp[i]) < 0)
            return i;
    return V - 1;
}

// Embed the original float32 payload in the executable.
__asm__(
    ".pushsection .rodata\n.balign 32\ncheckpoint:\n.incbin \"build/weights\"\n.popsection");
extern const float checkpoint[COUNT];

int main(int argc, char **argv) {
    for (int i = 0; i < COUNT; i++)
        weights[i] = checkpoint[i];
    embeddings(embed, input_word, input_meaning);
    embeddings(readout, output_word, output_meaning);
    if (argc == 3 && !strcmp(argv[1], "--check")) {
        int n = encode(argv[2]);
        if (!n)
            return 1;
        forward(n);
        return fwrite(lp, sizeof(lp[0]), n, stdout) != (size_t)n;
    }
    char *line = NULL;
    size_t size = 0;
    puts("Daughter — start a poem with ~ or type /quit");
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (getline(&line, &size, stdin) < 0)
            break;
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "/quit"))
            break;
        int n = encode(line);
        if (!n)
            continue;
        printf("+ ");
        for (int i = 0; i < 80; i++) {
            forward(n);
            int id = sample(lp[n - 1]);
            fputs(vocab[id], stdout);
            n = push(n, id);
        }
        puts("");
    }
    free(line);
    return 0;
}
