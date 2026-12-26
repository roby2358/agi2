// Private, single-threaded adapter. The simulator owns inference and calibration.
#include "daughter.c"

void configure(int strategy, const Row *inputs) {
    daughter_init();
    mode = strategy;
    if (mode == DISCRETE) prepare_pointer(w_pointer_q, w_pointer_k, w_position_2);
    if (!inputs) return;
    memcpy(embed, inputs, sizeof embed);
    memset(means, 0, sizeof means);
    compile_head(0, w_layers_0_heads_0_q, w_layers_0_heads_0_k, w_layers_0_heads_0_v, w_layers_0_heads_0_o);
    compile_head(1, w_layers_0_heads_1_q, w_layers_0_heads_1_k, w_layers_0_heads_1_v, w_layers_0_heads_1_o);
}

void run_rows(int count, int n, const int *tokens, double *out, Row *normalized) {
    for (int i=0; i<count; i++, tokens+=n, out+=n*V) {
        memcpy(ids, tokens, n*sizeof(int));
        forward(n, 0);
        memcpy(out, lp, n*sizeof *lp);
        if (normalized) {
            memcpy(normalized, h, n*sizeof(Row));
            normalized += n;
        }
    }
}

// One additive intervention at the final position after the first block.
void intervene(int count, int n, const int *tokens, const Row *delta, Row *state, double *out) {
    for (int i=0; i<count; i++, tokens+=n) {
        memcpy(ids, tokens, n*sizeof(int));
        first_layer(n, 0);
        if (state) memcpy(state[i], x[n-1], sizeof(Row));
        if (!delta) continue;
        for (int k=0; k<D; k++) x[n-1][k] += delta[i][k];
        if (mode == INTERTWINED || mode == DISCRETE) {
            intertwined_attention(n, 0);
        } else {
            prepare_attention(n, 0);
            head(n,0,0,w_layers_1_heads_0_q,w_layers_1_heads_0_k,w_layers_1_heads_0_v,w_layers_1_heads_0_o,w_position_0);
            head(n,0,1,w_layers_1_heads_1_q,w_layers_1_heads_1_k,w_layers_1_heads_1_v,w_layers_1_heads_1_o,w_position_1);
        }
        feedforward(n,0,w_layers_1_first,w_layers_1_second);
        if (mode == DISCRETE) prepare_features(n,0);
        predict(n,0,mode==DISCRETE ? BOTH_RULES : 0,w_bias,w_pointer_q,w_pointer_k,w_position_2);
        memcpy(out+i*V,lp[n-1],sizeof *lp);
    }
}

void rollout(int count, int n, int steps, int flags, const int *tokens, const double *noise, int *out) {
    for (int i=0; i<count; i++,tokens+=n) {
        memcpy(ids,tokens,n*sizeof(int));
        for (int j=0; j<steps; j++,noise+=V) {
            int t=n+j;
            forward_range(t,j ? t-1 : 0,flags);
            double best=-INFINITY;
            int winner=0;
            for (int c=0; c<V; c++) {
                double score=lp[t-1][c]/.85 + noise[c];
                if (c!=1 && score>best) { winner=c; best=score; }
            }
            *out++=ids[t]=winner;
        }
    }
}
