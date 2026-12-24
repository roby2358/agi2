// The previous character supplies the first half of Daughter's key.
typedef struct {
    Row second_prior[V + 1];
    double score[3][3][2][V + 1][V + 1];
} FieldTables;
static FieldTables fields[2];
static int expanded;

static int read_fields(int h) {
    char path[64];
    snprintf(path, sizeof path, "build/fields%d", h);
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    int ok = fread(&fields[h], sizeof(FieldTables), 1, f) == 1 && fgetc(f) == EOF;
    fclose(f);
    return ok;
}
static int symbol_at(int t) { return t < 0 ? V : ids[t]; }

static void field_head(int h, int t, Row out) {
    const FieldTables *f = &fields[h];
    const Composed *c = &compiled[h];
    double scores[64];
    for (int j = 0; j <= t; j++) {
        double s = p->position[h][t][j];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                int q = symbol_at(t - a);
                s += f->score[a][b][1][q][symbol_at(j - b)];
                if (j)
                    s += f->score[a][b][0][q][symbol_at(j - b - 1)];
            }
        scores[j] = s;
    }
    softmax(scores, t + 1);
    for (int j = 0; j <= t; j++) {
        const double *delta = c->delta[c->index[ids[j]][symbol_at(j - 1)]];
        for (int i = 0; i < D; i++)
            out[i] += scores[j] *
                      (c->base[ids[j]][i] + delta[i] + f->second_prior[symbol_at(j - 2)][i]);
    }
}
