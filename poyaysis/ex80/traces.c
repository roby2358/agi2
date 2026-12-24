#include <stdlib.h>
// Instrument the frozen ex79 circuit without modifying that experiment.
#define main unused_driver
#include "../ex79/replay.c"
#undef main
#include "composed.h"
#include "field_tables.h"
#include "headmaps.c"

static double threshold;
static Row channels[64][4];
static int voted[4];

static void vote(int layer, int head, int t, Row update, int votes) {
    double a[T];
    const Row *v;
    if (layer) {
        const Second *b = &p->second[head];
        address(t, head, a, N, b->left, b->right);
        v = b->value;
    } else {
        const First *b = &p->first[head];
        address(t, head, a, V, b->left, b->right);
        v = b->value;
    }
    softmax(a, t + 1);
    if (head == 0 && threshold > 0) {
        int best = 0;
        for (int j = 1; j <= t; j++)
            if (a[j] > a[best])
                best = j;
        if (a[best] >= threshold) {
            memcpy(update, v[state[best]], sizeof(Row));
            return;
        }
    }
    voted[2 * layer + head]++;
    int prior = 0;
    double cum = 0;
    for (int j = 0; j <= t; j++) {
        cum += a[j];
        int end = j == t ? votes : (int)floor(cum * votes + .5);
        if (end != prior)
            for (int i = 0; i < D; i++)
                update[i] += (end - prior) * v[state[j]][i] / votes;
        prior = end;
    }
}

static void simulate(int n, int votes, double local, double broad, int mask) {
    for (int t = 0; t < n; t++)
        memcpy(x[t], p->embed[ids[t]], sizeof(Row));
    for (int l = 0; l < 2; l++)
        for (int t = 0; t < n; t++) {
            state[t] = l ? classify(1, t) : ids[t];
            Row a = {0}, b = {0};
            for (int head = 0; head < 2; head++) {
                double *out = head ? b : a;
                if (l && expanded)
                    field_head(head, t, out);
                else if (l && (replace_heads & (1 << head)))
                    compose_head(head, t, out);
                else if (votes == 1 || (!(mask & (1 << (2 * l + head))) && threshold == 0))
                    attend(l, head, t, out);
                else
                    vote(l, head, t, out, votes);
                memcpy(channels[t][2 * l + head], out, sizeof(Row));
            }
            for (int i = 0; i < D; i++)
                x[t][i] += local * a[i] + broad * b[i];
            const double *ff = p->update[l][classify(2 * l, t)];
            for (int i = 0; i < D; i++)
                x[t][i] += ff[i];
        }
    for (int t = 0; t < n; t++)
        predict(t);
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 7)
        return 2;
    threshold = argc >= 6 ? atof(argv[5]) : 0;
    int extra = argc == 7 ? atoi(argv[6]) : 0;
    int votes = atoi(argv[1]);
    if (votes < 1 || votes > 65536)
        return 2;
    double local = atof(argv[2]), broad = atof(argv[3]);
    int fd = open("../ex79/build/program", O_RDONLY);
    if (fd < 0)
        return 1;
    Program *program = mmap(NULL, sizeof(Program), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    p = program;
    if (p == MAP_FAILED || (extra == 3 && !load_maps(program)))
        return 1;
    hard = 1;
    expanded = extra == 8 || extra == 9;
    if (expanded && (!read_fields(0) || !read_fields(1)))
        return 4;
    replace_heads = expanded || extra == 7 ? 3 : extra >= 4 && extra <= 6 ? extra - 3 : 0;
    for (int h = 0; h < 2; h++)
        if ((replace_heads & (1 << h)) && !load_composed(h))
            return 4;
    while (fread(ids, sizeof(*ids), 64, stdin) == 64) {
        for (int i = 0; i < 64; i++)
            if (ids[i] >= V)
                return 3;
        if (!extra && votes == 1 && local == 1 && broad == 1)
            run(64);
        else
            simulate(64, votes, local, broad, argc >= 5 ? atoi(argv[4]) : 15);
        for (int t = 0; t < 64; t++) {
            double ss = 0;
            for (int j = 0; j < D; j++)
                ss += x[t][j] * x[t][j];
            double scale = sqrt(ss / D + 1e-6);
            for (int j = 0; j < D; j++)
                x[t][j] /= scale;
        }
        fwrite(x, sizeof(Row), 64, stdout);
        if (extra == 1 || extra == 7 || extra == 9)
            fwrite(channels, sizeof channels, 1, stdout);
    }
    if (extra == 2)
        fprintf(stderr, "%d %d %d %d\n", voted[0], voted[1], voted[2], voted[3]);
}
