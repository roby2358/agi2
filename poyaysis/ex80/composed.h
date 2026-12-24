// Precompiled character-pair values and byte gates for 64-character windows.
typedef struct {
    Row base[V];
    int index[V][V + 1];
    Row *delta;
    unsigned char gate[63][V][V];
} Composed;

static Composed compiled[2];
static int replace_heads;

static int load_composed(int head) {
    Composed *c = &compiled[head];
    char path[64];
    snprintf(path, sizeof path, "build/composed%d", head);
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    int count;
    if (fread(&count, sizeof count, 1, f) != 1 || count < 1 || count > V * (V + 1)) {
        fclose(f);
        return 0;
    }
    c->delta = malloc(sizeof(Row) * count);
    int ok = c->delta && fread(c->base, sizeof c->base, 1, f) == 1 &&
             fread(c->index, sizeof c->index, 1, f) == 1 &&
             fread(c->delta, sizeof(Row), count, f) == (size_t)count &&
             fread(c->gate, sizeof c->gate, 1, f) == 1 && fgetc(f) == EOF;
    fclose(f);
    if (!ok)
        return 0;
    for (int i = 0; i < V; i++)
        for (int j = 0; j <= V; j++)
            if (c->index[i][j] < 0 || c->index[i][j] >= count)
                return 0;
    return 1;
}

static void compose_head(int head, int t, Row out) {
    const Composed *c = &compiled[head];
    for (int j = t; j >= 0; j--) {
        int token = ids[j], prior = j ? ids[j - 1] : V;
        int weight = j == t ? 255 : c->gate[t - j - 1][ids[t]][token];
        if (!weight)
            continue;
        const double *delta = c->delta[c->index[token][prior]];
        for (int i = 0; i < D; i++) {
            double v = c->base[token][i] + delta[i];
            out[i] += (weight / 255.) * (v - out[i]);
        }
    }
}
