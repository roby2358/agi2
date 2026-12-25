// Ex94 provides stable selection, reference endpoints and the signed continuation.
#include "../ex94/budget.c"

typedef struct {
    const void *score, *value;
    int bits, recent;
} Map;

// Little-endian bit stream. Read a second byte only for a crossing entry.
int unpack_code(const unsigned char *p, int index, int bits) {
    int bit = index * bits, byte = bit / 8, shift = bit % 8;
    unsigned int word = p[byte];
    if (shift + bits > 8) word |= (unsigned int)p[byte + 1] << 8;
    return (word >> shift) & ((1u << bits) - 1);
}

static double lookup_priority(const void *p, int bits, int index) {
    return bits > 0 ? unpack_code(p, index, bits) : ((const double *)p)[index];
}

static int choose(double *keys, int n, int recent, unsigned char *take) {
    if (!recent) return select_reads(keys, n, 25, take);
    double reversed[2*T];
    unsigned char chosen[2*T];
    for (int i=0; i<n; i++) reversed[i] = keys[n-1-i];
    int count = select_reads(reversed, n, 25, chosen);
    for (int i=0; i<n; i++) take[i] = chosen[n-1-i];
    return count;
}

static void ranked_head(Map map, int n, int head, const double *position, double *counts) {
    const Exact *e = &tables[head];
    const Means *m = &means[head];
    int grouped = map.bits == -1;
    int width = grouped ? SCORE_RULES : V*V;
    int offset = head * 2 * width;
    for (int t=0; t<n; t++) {
        int q = ids[t];
        double s[2*T], v[T], a[T], mix[VALUE_RANK] = {0};
        unsigned char score[2*T], value[T];
        for (int j=0; j<=t; j++) {
            int c = ids[j];
            int pair = offset + (grouped ? rule(q,c) : q*V+c);
            int token = grouped ? head*GROUPS+labels[0][c] : head*V+c;
            s[2*j] = lookup_priority(map.score,map.bits,pair+width);
            if (j<t) s[2*j+1] = lookup_priority(map.score,map.bits,pair);
            v[j] = lookup_priority(map.value,map.bits,token);
        }
        counts[3*t] += choose(s,2*t+1,map.recent,score);
        counts[3*t+1] += choose(v,t+1,map.recent,value);
        for (int j=0; j<=t; j++) {
            int c = ids[j];
            a[j] = (score[2*j] ? e->right[q][c] : m->right[rule(q,c)]) + position[t*T+j];
            if (j) {
                int prev = ids[j-1];
                a[j] += score[2*j-1] ? e->left[q][prev] : m->left[rule(q,prev)];
            }
        }
        softmax(a,t+1);
        for (int j=0; j<=t; j++) {
            int c = ids[j];
            const double *row = value[j] ? e->values[c] : m->values[labels[0][c]];
            if (value[j]) counts[3*t+2] += a[j];
            else for (int k=0; k<VALUE_RANK; k++) mix[k] += a[j]*m->code[c][k];
            for (int i=0; i<D; i++) add[t][i] += a[j]*row[i];
        }
        for (int k=0; k<VALUE_RANK; k++)
            for (int i=0; i<D; i++) add[t][i] += mix[k]*value_basis[head][k][i];
    }
}

int ranked(int count, int n, const int *tokens, const void *scores, const void *values,
           int bits, int recent, double *counts, Row *writes, double *logp) {
    if (count<1 || n<1 || n>T || bits < -1 || bits>4) return 1;
    daughter_init();
    Map map = {scores,values,bits,recent};
    for (int i=0; i<count; i++) {
        memcpy(ids,tokens+i*n,n*sizeof *ids);
        for (int j=0;j<n;j++) if (ids[j]<0 || ids[j]>=V) return 2;
        clear_attention(n,0);
        ranked_head(map,n,0,w_position_0,counts);
        ranked_head(map,n,1,w_position_1,counts);
        memcpy(writes+i*n,add,n*sizeof *add);
    }
    return finish_write(count,n,tokens,writes,logp);
}
