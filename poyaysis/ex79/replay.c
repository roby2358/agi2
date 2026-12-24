// Daughter approximated by finite response tables. No learned matrix products.
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { D = 128, T = 128, V = 384, N = 4 * V };
typedef double Row[D];
typedef struct {
    double left[V][V], right[V][V];
    Row value[V];
} First;
typedef struct {
    double left[N][N], right[N][N];
    Row value[N];
} Second;
typedef struct {
    Row embed[V];
    double bias[T][V], position[3][T][T], nodes[4][V][4][2];
    Row update[2][N];
    First first[2];
    Second second[2];
    double left[N][N], right[N][N], logits[N][V];
} Program;
static const Program *p;
static int hard;
static unsigned short ids[T];
static int state[T];
static Row x[T];

static int classify(int tree, int t) {
    int c = ids[t], slot = 1;
    double squares = 0;
    for (int j = 0; j < D; j++)
        squares += x[t][j] * x[t][j];
    double scale = sqrt(squares / D + 1e-6);
    while (slot < 4) {
        const double *test = p->nodes[tree][c][slot];
        slot = 2 * slot + (x[t][(int)test[0]] / scale > test[1]);
    }
    return 4 * c + slot - 4;
}

static void softmax(double *a, int n) {
    double max = a[0], sum = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > max)
            max = a[i];
    for (int i = 0; i < n; i++)
        sum += (a[i] = exp(a[i] - max));
    for (int i = 0; i < n; i++)
        a[i] /= sum;
}

static void address(int t, int head, double *scores, int size, const double left[][size],
                    const double right[][size]) {
    int q = state[t];
    for (int j = 0; j <= t; j++) {
        double prior = j ? left[q][state[j - 1]] : 0;
        scores[j] = prior + right[q][state[j]] + p->position[head][t][j];
    }
}

static void attend(int layer, int head, int t, Row update) {
    double scores[T];
    const Row *values;
    if (layer) {
        const Second *a = &p->second[head];
        address(t, head, scores, N, a->left, a->right);
        values = a->value;
    } else {
        const First *a = &p->first[head];
        address(t, head, scores, V, a->left, a->right);
        values = a->value;
    }
    if (hard) {
        int best = 0;
        for (int j = 1; j <= t; j++)
            if (scores[j] > scores[best])
                best = j;
        for (int i = 0; i < D; i++)
            update[i] += values[state[best]][i];
        return;
    }
    softmax(scores, t + 1);
    for (int j = 0; j <= t; j++) {
        const double *v = values[state[j]];
        for (int i = 0; i < D; i++)
            update[i] += scores[j] * v[i];
    }
}

static void predict(int t) {
    double both[V + T];
    state[t] = classify(3, t);
    for (int i = 0; i < V; i++)
        both[i] = p->logits[state[t]][i] + p->bias[t][i];
    address(t, 2, both + V, N, p->left, p->right);
    softmax(both, V + t + 1);
    for (int j = 0; j <= t; j++)
        both[ids[j]] += both[V + j];
    fwrite(both, sizeof(double), V, stdout);
}

static void run(int n) {
    for (int t = 0; t < n; t++)
        memcpy(x[t], p->embed[ids[t]], sizeof(Row));
    for (int l = 0; l < 2; l++) {
        for (int t = 0; t < n; t++) {
            state[t] = l ? classify(1, t) : ids[t];
            Row change = {0};
            attend(l, 0, t, change);
            attend(l, 1, t, change);
            for (int j = 0; j < D; j++)
                x[t][j] += change[j];
            const double *ff = p->update[l][classify(2 * l, t)];
            for (int j = 0; j < D; j++)
                x[t][j] += ff[j];
        }
    }
    for (int t = 0; t < n; t++)
        predict(t);
}

int main(int argc, char **argv) {
    hard = argc == 2 && !strcmp(argv[1], "--hard");
    if (argc != 1 && !hard)
        return 4;
    int fd = open("build/program", O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size != (off_t)sizeof(Program))
        return 1;
    p = mmap(NULL, sizeof(Program), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
        return 1;
    int n;
    while ((n = getchar()) != EOF) {
        if (n < 1 || n > T || fread(ids, sizeof(*ids), n, stdin) != (size_t)n)
            return 2;
        for (int i = 0; i < n; i++)
            if (ids[i] >= V)
                return 2;
        run(n);
        if (fflush(stdout))
            return 3;
    }
    return 0;
}
