// Only the private build copy permits replacing the two frozen basis arrays.
#include "build/daughter.c"

void configure(const Row *basis, const Row offset, const Row mean_write) {
    memcpy(lift, basis, sizeof(Row)*RANK);
    memcpy(lift[RANK], offset, sizeof(Row));
    memcpy(restore, mean_write, sizeof(Row));
    compile_reduced(0, w_layers_1_heads_0_q, w_layers_1_heads_0_k, w_layers_1_heads_0_v, w_layers_1_heads_0_o, w_position_0);
    compile_reduced(1, w_layers_1_heads_1_q, w_layers_1_heads_1_k, w_layers_1_heads_1_v, w_layers_1_heads_1_o, w_position_1);
}

static void incoming(int t) {
    Reading local, broad;
    first_reads(t, &local, &broad);
    consequences_0(t, &local, &broad);
    normalize(context_history[t], x[t]);
}

static void exact_write(int t, Row state, Row write) {
    incoming(t);
    memcpy(state, x[t], sizeof(Row));
    second_reads(t, t, -1, NULL);
    memcpy(write, add[t], sizeof(Row));
}

// Collect clean states and writes, the floating approximation, and the
// signed simulator write, all with the same incoming state at all positions.
void capture(int n, const int *tokens, Row *states, Row *clean, Row *floating,
             Row *rounded, double (*reference)[V], double (*full)[V]) {
    memcpy(ids, tokens, sizeof(int)*n);
    mode = EXACT;
    for (int t=0; t<n; ++t) {
        exact_write(t, states[t], clean[t]);
        finish_exact(t);
    }
    memcpy(reference, lp, sizeof(lp[0])*n);
    memcpy(x, states, sizeof(Row)*n);
    intertwined_attention(n, 0);
    memcpy(rounded, add, sizeof(Row)*n);
    // Unrounded equivalent of reduced maps: lift the input, run exact
    // attention, retain projected coordinates plus the write mean.
    for (int t=0; t<n; ++t) {
        Row temp;
        memcpy(temp, lift[RANK], sizeof(Row));
        for (int j=0; j<RANK; ++j) {
            double a = dot(states[t], lift[j]);
            for (int k=0; k<D; ++k) temp[k] += a*lift[j][k];
        }
        normalize(context_history[t], temp);
        second_reads(t, t, -1, NULL);
        memcpy(floating[t],restore,sizeof(Row));
        for (int j=0; j<RANK; ++j) {
            double a = dot(add[t], lift[j]);
            for (int k=0; k<D; ++k) floating[t][k] += a*lift[j][k];
        }
    }
    mode = INTERTWINED;
    forward(n,0);
    memcpy(full, lp, sizeof(lp[0])*n);
}

// Patch each row separately with an exact preceding pointer history, or
// apply the intervention at every position and rebuild pointer history.
void replay(int n, const int *tokens, const Row *states, const Row *writes,
            double (*output)[V], const Row *reference) {
    mode = EXACT;
    memcpy(ids, tokens, sizeof(int)*n);
    for (int t=0; t<n; ++t) {
        memcpy(x[t], states[t], sizeof(Row));
        memcpy(add[t], writes[t], sizeof(Row));
        finish_exact(t);
        if (reference) {
            memcpy(output[t],lp[t],sizeof(lp[0]));
            memcpy(x[t], states[t], sizeof(Row));
            memcpy(add[t], reference[t], sizeof(Row));
            finish_exact(t);
        }
    }
    if (!reference) memcpy(output, lp, sizeof(lp[0])*n);
}

// path 0 and 1 run untouched C modes. Path 2 replaces just the second
// write and optionally restores oracle coordinates on this path's prefix.
void generate(int n, int path, const double (*noise)[V], int *output,
              const Row *axes, int count) {
    mode = path==1 ? INTERTWINED : EXACT;
    ids[0]=0;
    for (int t=0; t<n; ++t) {
        if (path>=2) {
            Row state, clean;
            exact_write(t,state,clean);
            intertwined_attention(t+1,t);
            Row delta;
            for(int k=0;k<D;++k) delta[k]=clean[k]-add[t][k];
            // Path 3+t enables one intervention at position t.
            for(int j=0;j<count && (path==2 || path==t+3);++j) {
                double a=dot(delta,axes[j]);
                for(int k=0;k<D;++k) add[t][k]+=a*axes[j][k];
            }
            finish_exact(t);
        } else forward(t+1,t);
        int best=0;
        for(int i=2;i<V;++i)
            if(lp[t][i]/.85+noise[t][i]>lp[t][best]/.85+noise[t][best]) best=i;
        output[t]=best;
        if(t+1<n) ids[t+1]=best;
    }
}
