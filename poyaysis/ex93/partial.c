// Keep the simulator's exact tables and signed continuation unchanged.
#include "../ex80/bridge.c"

enum { ADDRESS = 1, RETRIEVE = 2 };
typedef struct {
    const unsigned char *roles;
    double *counts;
} Policy;

static int literal(Policy p, int q, int c) {
    p.counts[0]++;
    if (pair_exception[0][q * V + c]) return 1;
    if ((p.roles[q] | p.roles[c]) & ADDRESS) {
        p.counts[1]++;
        return 1;
    }
    return 0;
}

static void partial_head(Policy p, int n, int head, const double *pos) {
    const Exact *e = &tables[head];
    const Means *m = &means[head];
    for (int t = 0; t < n; t++) {
        double a[T], mix[VALUE_RANK] = {0};
        int q = ids[t];
        for (int j = 0; j <= t; j++) {
            int c = ids[j];
            a[j] = (literal(p,q,c) ? e->right[q][c] : m->right[rule(q,c)]) + pos[t*T+j];
            if (j) {
                int prev = ids[j-1];
                a[j] += literal(p,q,prev) ? e->left[q][prev] : m->left[rule(q,prev)];
            }
        }
        softmax(a, t+1);
        for (int j = 0; j <= t; j++) {
            int c = ids[j];
            const double *row;
            p.counts[2]++;
            if (p.roles[c] & RETRIEVE) {
                row = e->values[c];
                p.counts[3]++;
                p.counts[4] += a[j];
            } else {
                row = m->values[labels[0][c]];
                for (int k = 0; k < VALUE_RANK; k++)
                    mix[k] += a[j] * m->code[c][k];
            }
            for (int i = 0; i < D; i++) add[t][i] += a[j] * row[i];
        }
        for (int k = 0; k < VALUE_RANK; k++)
            for (int i = 0; i < D; i++) add[t][i] += mix[k] * value_basis[head][k][i];
    }
}

int partial(int count, int n, const int *tokens, const unsigned char *roles,
            double *counts, Row *writes, double *logp) {
    if (count < 1 || n < 1 || n > T) return 1;
    daughter_init();
    Policy p = {roles, counts};
    for (int b = 0; b < count; b++) {
        memcpy(ids, tokens+b*n, n*sizeof *ids);
        for (int i = 0; i < n; i++) if (ids[i]<0 || ids[i]>=V) return 2;
        clear_attention(n, 0);
        partial_head(p, n, 0, w_position_0);
        partial_head(p, n, 1, w_position_1);
        memcpy(writes+b*n, add, n*sizeof *add);
    }
    return finish_write(count,n,tokens,writes,logp);
}
