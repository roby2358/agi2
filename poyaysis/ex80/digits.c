// Numerical control. A scalar bin selects fixed contributions by its base-16 digits.
// The resulting sums approximate the original linear maps, not semantic categories.
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
enum { D = 128, T = 128, V = 384 };
typedef double Row[D];
typedef struct {
    Row embed[V];
    double bias[T][V], pos[3][T][T];
    struct {
        double left[V][V], right[V][V];
        Row value[V];
    } first[2];
    double bank[12][D * 16 * D];
    double vocab[D * 16 * V];
} Tables;
static const Tables *p;
static int votes, precision, mask;
static unsigned short ids[T];
static Row x[T], h[T], keys[T], values[T], delta[T];

static void normalize(Row dst, const Row src) {
    double sum = 0;
    for (int j = 0; j < D; j++)
        sum += src[j] * src[j];
    double scale = sqrt(sum / D + 1e-6);
    for (int j = 0; j < D; j++)
        dst[j] = src[j] / scale;
}

static void retrieve(const double *bank, const Row in, double *out, int width) {
    // Each digit slot has its own sum. No learned coefficients multiply the signal.
    double acc[8][V] = {0};
    int top = 0;
    for (int j = 0; j < D; j++) {
        long value = lrint(ldexp(in[j], precision));
        unsigned long code = labs(value);
        for (int k = 0; code; k++, code >>= 4) {
            if (k >= 8)
                abort();
            if (k > top)
                top = k;
            const double *r = bank + (16 * j + (code & 15)) * width;
            if (value < 0)
                for (int i = 0; i < width; i++)
                    acc[k][i] -= r[i];
            else
                for (int i = 0; i < width; i++)
                    acc[k][i] += r[i];
        }
    }
    for (int i = 0; i < width; i++) {
        double sum = acc[top][i];
        for (int k = top - 1; k >= 0; k--)
            sum = 16 * sum + acc[k][i];
        out[i] = ldexp(sum, -precision);
    }
}

static void context(int t, int bank, int head, double *a) {
    Row q;
    retrieve(p->bank[bank], h[t], q, D);
    retrieve(p->bank[bank + 1], h[t], keys[t], D);
    for (int j = 0; j <= t; j++) {
        double s = 0;
        if (j)
            for (int i = 0; i < 64; i++)
                s += q[i] * keys[j - 1][i];
        for (int i = 64; i < D; i++)
            s += q[i] * keys[j][i];
        a[j] = s / sqrt(D) + p->pos[head][t][j];
    }
}

static int winner(double *a, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > a[best])
            best = i;
    return best;
}

static void softmax(double *a, int n) {
    double m = a[winner(a, n)], total = 0;
    for (int i = 0; i < n; i++)
        total += (a[i] = exp(a[i] - m));
    for (int i = 0; i < n; i++)
        a[i] /= total;
}

static void attend(int layer, int head, int t) {
    double a[T];
    if (layer) {
        int b = 4 + 3 * head;
        context(t, b, head, a);
        retrieve(p->bank[b + 2], h[t], values[t], D);
    } else {
        int c = ids[t];
        for (int j = 0; j <= t; j++)
            a[j] = (j ? p->first[head].left[c][ids[j - 1]] : 0) +
                   p->first[head].right[c][ids[j]] + p->pos[head][t][j];
        memcpy(values[t], p->first[head].value[c], sizeof(Row));
    }
    if (votes == 1 || !(mask & (1 << (2 * layer + head)))) {
        const double *v = values[winner(a, t + 1)];
        for (int i = 0; i < D; i++)
            delta[t][i] += v[i];
        return;
    }
    softmax(a, t + 1);
    // Round cumulative shares to keep the number of votes exactly fixed.
    double cum = 0;
    int prior = 0;
    Row total = {0};
    for (int j = 0; j <= t; j++) {
        cum += a[j];
        int end = j == t ? votes : (int)floor(cum * votes + .5);
        int count = end - prior;
        if (count)
            for (int i = 0; i < D; i++)
                total[i] += count * values[j][i];
        prior = end;
    }
    for (int i = 0; i < D; i++)
        delta[t][i] += total[i] / votes;
}

static void run(int n) {
    for (int t = 0; t < n; t++)
        memcpy(x[t], p->embed[ids[t]], sizeof(Row));
    for (int l = 0; l < 2; l++) {
        memset(delta, 0, sizeof delta);
        if (l)
            for (int t = 0; t < n; t++)
                normalize(h[t], x[t]);
        for (int head = 0; head < 2; head++)
            for (int t = 0; t < n; t++)
                attend(l, head, t);
        for (int t = 0; t < n; t++) {
            Row input, act, change;
            for (int i = 0; i < D; i++)
                x[t][i] += delta[t][i];
            normalize(input, x[t]);
            retrieve(p->bank[l * 2], input, act, D);
            for (int i = 0; i < D; i++)
                if (act[i] < 0)
                    act[i] = 0;
            retrieve(p->bank[l * 2 + 1], act, change, D);
            for (int i = 0; i < D; i++)
                x[t][i] += change[i];
        }
    }
    for (int t = 0; t < n; t++) {
        double a[V + T];
        normalize(h[t], x[t]);
        retrieve(p->vocab, h[t], a, V);
        for (int i = 0; i < V; i++)
            a[i] += p->bias[t][i];
        context(t, 10, 2, a + V);
        softmax(a, V + t + 1);
        for (int j = 0; j <= t; j++)
            a[ids[j]] += a[V + j];
        fwrite(a, sizeof(double), V, stdout);
    }
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4)
        return 1;
    mask = argc == 4 ? atoi(argv[3]) : 15;
    precision = atoi(argv[1]);
    votes = atoi(argv[2]);
    if (precision < 0 || precision > 24 || votes < 1 || votes > (1 << 24))
        return 1;
    int fd = open("build/digits", O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size != sizeof(Tables))
        return 2;
    p = mmap(NULL, sizeof(Tables), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
        return 3;
    int n;
    while ((n = getchar()) != EOF) {
        if (!n || n > T || fread(ids, sizeof(*ids), n, stdin) != (size_t)n)
            return 4;
        for (int i = 0; i < n; i++)
            if (ids[i] >= V)
                return 5;
        run(n);
    }
}
