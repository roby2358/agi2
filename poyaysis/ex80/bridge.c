// In-process experiment adapter. Reuse the sibling simulator unchanged.
#include "daughter.c"

// With supplied=0 return the simulator's layer-1 attention update, first
// layer state and probabilities. Otherwise finish from caller-supplied rows.
int batch(int count, int n, const int *tokens, int strategy, int supplied,
          int flags, Row *state, Row *update, double *logp) {
    if (strategy < 0 || strategy >= 6 || n < 1 || n > T || count < 1)
        return 1;
    daughter_init();
    // Preserve ex85 controls 2 and 3. New public programs use slots 4 and 5.
    mode = (int[]){EXACT, CORRECTED, LEGACY, LEGACY_ROUTED, INTERTWINED, DISCRETE}[strategy];
    if (flags) prepare_pointer(w_pointer_q, w_pointer_k, w_position_2);
    for (int i = 0; i < count; i++) {
        memcpy(ids, tokens, n * sizeof *ids);
        for (int j = 0; j < n; j++) if (ids[j]<0 || ids[j]>=V) return 2;
        if (supplied) {
            memcpy(x, state, n * sizeof *x);
            memcpy(add, update, n * sizeof *add);
            feedforward(n, 0, w_layers_1_first, w_layers_1_second);
            if (flags) prepare_features(n, 0);
            predict(n, 0, flags, w_bias, w_pointer_q, w_pointer_k, w_position_2);
        } else {
            forward_range(n, 0, flags);
            memcpy(update, add, n * sizeof *add);
            first_layer(n, 0);
            memcpy(state, x, n * sizeof *x);
        }
        memcpy(logp, lp, n * sizeof *lp);
        state += n;
        update += n;
        tokens += n;
        logp += n * V;
    }
    return 0;
}

// Save the residual after each operation and the actual second attention write.
// Bits 0..3 restore one dense component at a time, leaving its inputs untouched.
int trace_batch(int count, int n, const int *tokens, int restore_mask, int flags,
                Row *rows, double *logp) {
    if (n < 1 || n > T || count < 1) return 1;
    daughter_init();
    if (flags) prepare_pointer(w_pointer_q, w_pointer_k, w_position_2);
    for (int i = 0; i < count; i++, tokens += n, rows += 5*n, logp += n*V) {
        for (int t = 0; t < n; t++) {
            if (tokens[t] < 0 || tokens[t] >= V) return 2;
            ids[t] = tokens[t];
            memcpy(x[t], embed[ids[t]], sizeof(Row));
        }
        mode = restore_mask & 1 ? EXACT : INTERTWINED;
        clear_attention(n, 0);
        table_head(n, 0, 0, w_position_0);
        table_head(n, 0, 1, w_position_1);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < D; j++) rows[t][j] = x[t][j] + add[t][j];
        mode = restore_mask & 2 ? EXACT : INTERTWINED;
        feedforward(n, 0, w_layers_0_first, w_layers_0_second);
        memcpy(rows+n, x, n*sizeof(Row));
        if (restore_mask & 4) {
            prepare_attention(n, 0);
            head(n, 0, 0, w_layers_1_heads_0_q, w_layers_1_heads_0_k, w_layers_1_heads_0_v, w_layers_1_heads_0_o, w_position_0);
            head(n, 0, 1, w_layers_1_heads_1_q, w_layers_1_heads_1_k, w_layers_1_heads_1_v, w_layers_1_heads_1_o, w_position_1);
        } else {
            intertwined_attention(n, 0);
        }
        memcpy(rows+4*n, add, n*sizeof(Row));
        for (int t = 0; t < n; t++)
            for (int j = 0; j < D; j++) rows[2*n+t][j] = x[t][j] + add[t][j];
        mode = restore_mask & 8 ? EXACT : INTERTWINED;
        feedforward(n, 0, w_layers_1_first, w_layers_1_second);
        memcpy(rows+3*n, x, n*sizeof(Row));
        if (flags) prepare_features(n, 0);
        predict(n, 0, flags, w_bias, w_pointer_q, w_pointer_k, w_position_2);
        memcpy(logp, lp, n*sizeof *lp);
    }
    return 0;
}

// Accept an externally assembled sum of the two first-layer head writes.
// All later operations use the public intertwined program.
int finish_write(int count, int n, const int *tokens, const Row *writes0, double *logp) {
    if (count < 1 || n < 1 || n > T) return 1;
    daughter_init();
    mode = INTERTWINED;
    for (int i = 0; i < count; i++, tokens += n, writes0 += n, logp += n*V) {
        for (int t = 0; t < n; t++) {
            if (tokens[t] < 0 || tokens[t] >= V) return 2;
            ids[t] = tokens[t];
            memcpy(x[t], embed[ids[t]], sizeof(Row));
        }
        memcpy(add, writes0, n * sizeof(Row));
        feedforward(n, 0, w_layers_0_first, w_layers_0_second);
        intertwined_attention(n, 0);
        feedforward(n, 0, w_layers_1_first, w_layers_1_second);
        predict(n, 0, 0, w_bias, w_pointer_q, w_pointer_k, w_position_2);
        memcpy(logp, lp, n * sizeof *lp);
    }
    return 0;
}
