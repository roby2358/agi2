// Reuse ex93's two unrestricted policies and the same C continuation.
#include "../ex93/partial.c"

typedef struct {
    const void *score, *value;
    int packed;
    int score_pct, value_pct;
    double *counts;
} Budget;

static double priority_at(const void *table, int index, int packed) {
    if (packed) return (((const unsigned char *)table)[index/8] >> (index%8)) & 1;
    return ((const double *)table)[index];
}

// Stable descending order. Only the selected prefix needs to be sorted.
int select_reads(const double *priority, int n, int pct, unsigned char *take) {
    if (n < 1 || n > 2*T || pct < 0 || pct > 100) return -1;
    int order[2*T], k = n*pct/100;
    memset(take, k == n, n);
    if (!k || k == n) return k;
    for (int i = 0; i < n; i++) {
        int j = i < k ? i : k;
        while (j && priority[i] > priority[order[j-1]]) {
            if (j < k) order[j] = order[j-1];
            j--;
        }
        if (j < k) order[j] = i;
    }
    for (int i = 0; i < k; i++) take[order[i]] = 1;
    return k;
}

static void budget_head(Budget b, int n, int hidx, const double *pos) {
    const Exact *e = &tables[hidx];
    const Means *m = &means[hidx];
    int left = 2*hidx*V*V, right = left + V*V;
    for (int t = 0; t < n; t++) {
        double s[2*T], v[T], a[T], mix[VALUE_RANK] = {0};
        unsigned char exact_score[2*T], exact_value[T];
        int q = ids[t];
        // Source j contributes the current key at j and the prior key at j+1.
        for (int j = 0; j <= t; j++) {
            int pair = q*V + ids[j];
            s[2*j] = priority_at(b.score,right+pair,b.packed);
            if (j < t) s[2*j+1] = priority_at(b.score,left+pair,b.packed);
            v[j] = priority_at(b.value,hidx*V+ids[j],b.packed);
        }
        double *counts = b.counts + 3*t;
        counts[0] += select_reads(s, 2*t+1, b.score_pct, exact_score);
        counts[1] += select_reads(v, t+1, b.value_pct, exact_value);
        for (int j = 0; j <= t; j++) {
            int c = ids[j];
            a[j] = (exact_score[2*j] ? e->right[q][c] : m->right[rule(q,c)]) + pos[t*T+j];
            if (j) {
                int prev = ids[j-1];
                a[j] += exact_score[2*j-1] ? e->left[q][prev] : m->left[rule(q,prev)];
            }
        }
        softmax(a, t+1);
        for (int j = 0; j <= t; j++) {
            int c = ids[j];
            const double *row = exact_value[j] ? e->values[c] : m->values[labels[0][c]];
            if (exact_value[j]) counts[2] += a[j];
            else for (int k = 0; k < VALUE_RANK; k++)
                mix[k] += a[j] * m->code[c][k];
            for (int i = 0; i < D; i++) add[t][i] += a[j]*row[i];
        }
        for (int k = 0; k < VALUE_RANK; k++)
            for (int i = 0; i < D; i++) add[t][i] += mix[k]*value_basis[hidx][k][i];
    }
}

int budget(int count, int n, const int *tokens, const void *score, const void *value, int packed,
           int sp, int vp, double *counts, Row *writes, double *logp) {
    if (count < 1 || n < 1 || n > T || sp<0 || sp>100 || vp<0 || vp>100) return 1;
    daughter_init();
    Budget b = {score,value,packed,sp,vp,counts};
    for (int i = 0; i < count; i++) {
        memcpy(ids,tokens+i*n,n*sizeof *ids);
        for (int j=0;j<n;j++) if (ids[j]<0 || ids[j]>=V) return 2;
        clear_attention(n,0);
        budget_head(b,n,0,w_position_0);
        budget_head(b,n,1,w_position_1);
        memcpy(writes+i*n,add,n*sizeof *add);
    }
    return finish_write(count,n,tokens,writes,logp);
}
