// Include previous controls and the simulator's signed continuation.
#include "../ex95/packed.c"

// Each share is in eighths. Round a half-slot toward the equal split.
int window_size(int width, int share, int head) {
    int base = width / 4;
    int shift = base * (share - 4);
    int first = base + (shift + (shift < 0 ? -1 : 1)) / 4;
    return head == 0 ? first : 2 * base - first;
}

static void recent_head(int n, int head, int address, int retrieval,
                        const double *position, double *stats) {
    const Exact *e = &tables[head];
    const Means *m = &means[head];
    for (int t = 0; t < n; t++) {
        int q = ids[t];
        int keys = window_size(2*t+1, address, head);
        int values = window_size(t+1, retrieval, head);
        double a[T], mix[VALUE_RANK] = {0};
        double *count = stats + 3 * (head * n + t);
        for (int j = 0; j <= t; j++) {
            int c = ids[j], lag = t-j;
            int current = 2*lag < keys;
            count[0] += current;
            a[j] = (current ? e->right[q][c] : m->right[rule(q,c)]) + position[t*T+j];
            if (j) {
                int prev = ids[j-1], previous = 2*lag+1 < keys;
                count[0] += previous;
                a[j] += previous ? e->left[q][prev] : m->left[rule(q,prev)];
            }
        }
        softmax(a,t+1);
        for (int j = 0; j <= t; j++) {
            int c = ids[j];
            const double *row;
            if (t-j < values) {
                row = e->values[c];
                count[1]++;
                count[2] += a[j];
            } else {
                row = m->values[labels[0][c]];
                for (int k=0; k<VALUE_RANK; k++) mix[k] += a[j]*m->code[c][k];
            }
            for (int i=0; i<D; i++) add[t][i] += a[j]*row[i];
        }
        for (int k=0; k<VALUE_RANK; k++)
            for (int i=0; i<D; i++) add[t][i] += mix[k]*value_basis[head][k][i];
    }
}

int windows(int batch_size, int n, const int *tokens, int address, int retrieval,
            double *counts, Row *writes, double *logp) {
    if (batch_size < 1 || n < 1 || n > T || address < 0 || address > 8 ||
        retrieval < 0 || retrieval > 8) return 1;
    daughter_init();
    for (int i=0; i<batch_size; i++) {
        memcpy(ids, tokens+i*n, n*sizeof *ids);
        for (int j=0; j<n; j++) if (ids[j]<0 || ids[j]>=V) return 2;
        clear_attention(n,0);
        recent_head(n,0,address,retrieval,w_position_0,counts);
        recent_head(n,1,address,retrieval,w_position_1,counts);
        memcpy(writes+i*n,add,n*sizeof *add);
    }
    return finish_write(batch_size,n,tokens,writes,logp);
}
