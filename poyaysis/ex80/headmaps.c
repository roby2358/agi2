// Average a head's history entries. Queries keep their original rows.
static void pool_history(int size, int slots, double left[][size], double right[][size],
                         Row values[], const unsigned short labels[V], int mode) {
    int count[V] = {0};
    for (int c = 0; c < V; c++)
        count[labels[c]]++;
    if (mode & 1) {
        for (int q = 0; q < size; q++) {
            double a[V] = {0}, b[V] = {0};
            for (int j = 0; j < size; j++) {
                int g = labels[j / slots];
                a[g] += left[q][j];
                b[g] += right[q][j];
            }
            for (int j = 0; j < size; j++) {
                int g = labels[j / slots];
                if (count[g] > 1) {
                    left[q][j] = a[g] / (slots * count[g]);
                    right[q][j] = b[g] / (slots * count[g]);
                }
            }
        }
    }
    if (mode & 2) {
        Row sum[V] = {0};
        for (int j = 0; j < size; j++)
            for (int i = 0; i < D; i++)
                sum[labels[j / slots]][i] += values[j][i];
        for (int j = 0; j < size; j++) {
            int g = labels[j / slots];
            if (count[g] > 1)
                for (int i = 0; i < D; i++)
                    values[j][i] = sum[g][i] / (slots * count[g]);
        }
    }
}

static int load_maps(Program *program) {
    for (int h = 0; h < 4; h++) {
        unsigned short row[V + 1];
        if (fread(row, sizeof(*row), V + 1, stdin) != V + 1 || row[V] > 3)
            return 0;
        for (int j = 0; j < V; j++)
            if (row[j] >= V)
                return 0;
        if (!row[V])
            continue;
        if (h < 2) {
            First *a = &program->first[h];
            pool_history(V, 1, a->left, a->right, a->value, row, row[V]);
        } else {
            Second *a = &program->second[h - 2];
            pool_history(N, N / V, a->left, a->right, a->value, row, row[V]);
        }
    }
    return 1;
}
