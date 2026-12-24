// Only the offline decompiler links the floating-point reference.
#define main reference_main
#include "../ex76/daughter.c"
#undef main
#include "layout.h"

static Circuit rom;

static int distinct(double *values) {
    int count = 0;
    for (int i = 0; i < V; i++) {
        int j = 0;
        while (j < i && values[j] != values[i])
            j++;
        count += j == i;
    }
    return count;
}

static void extract(int id, double *q, double *key, double *value) {
    Table *table = &rom.lookup[id];
    Row queries[V], keys[V + 1] = {0};
    for (int c = 0; c < V; c++) {
        Row norm, val;
        normalize(norm, embed[c]);
        linear(queries[c], q, norm);
        linear(keys[c], key, norm);
        linear(val, value, norm);
        memcpy(table->value[c], val, sizeof val);
    }
    double witness[3][V];
    for (int a = 0; a < V; a++) {
        for (int b = 0; b <= V; b++) {
            Row pair;
            memcpy(pair, keys[b], sizeof(Row) / 2);
            for (int c = 0; c < V; c++) {
                memcpy(pair + D / 2, keys[c] + D / 2, sizeof(Row) / 2);
                double s = dot(queries[a], pair) / sqrt(D);
                memcpy(&table->score[a][b][c], &s, sizeof s);
                // Hold two arguments fixed at the character 月 (ID 15).
                if (b == 15 && c == 15)
                    witness[0][a] = s;
                if (a == 15 && c == 15 && b < V)
                    witness[1][b] = s;
                if (a == 15 && b == 15)
                    witness[2][c] = s;
            }
        }
    }
    printf("head %d: %zu entries, distinct witnesses (query, previous, current) = %d %d %d\n",
           id, sizeof(table->score) / sizeof(Word), distinct(witness[0]), distinct(witness[1]),
           distinct(witness[2]));
}

static void compile_bank(Bank bank, const double *coefficients) {
    for (int j = 0; j < D; j++) {
        Word bits;
        memcpy(&bits, coefficients + j, sizeof bits);
        if (bits == 0)
            continue;
        Wire *op = &bank[j];
        op->invert = bits >> 63;
        op->offset = (int)((bits >> 52) & 2047) - 1023 - 104;
        Word significand = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
        for (int bit = 0; bit <= 52; bit++)
            if ((significand >> bit) & 1)
                op->shifts[op->count++] = bit;
    }
}

int main(void) {
    for (int i = 0; i < COUNT; i++)
        weights[i] = checkpoint[i];
    embeddings(embed, input_word, input_meaning);
    embeddings(readout, output_word, output_meaning);
    memcpy(rom.input, embed, sizeof embed);
    for (int i = 0; i < V; i++)
        compile_bank(rom.output[i], readout[i]);
    memcpy(rom.bias_words, bias, sizeof rom.bias_words);
    memcpy(rom.position, position_0, sizeof rom.position[0]);
    memcpy(rom.position[1], position_1, sizeof rom.position[1]);
    memcpy(rom.position[2], position_2, sizeof rom.position[2]);
    extract(0, layers_0_heads_0_q, layers_0_heads_0_k, layers_0_heads_0_v);
    extract(1, layers_0_heads_1_q, layers_0_heads_1_k, layers_0_heads_1_v);
    double *maps[] = {
        layers_0_heads_0_o, layers_0_heads_1_o, layers_0_first,     layers_0_second,
        layers_1_heads_0_q, layers_1_heads_0_k, layers_1_heads_0_v, layers_1_heads_0_o,
        layers_1_heads_1_q, layers_1_heads_1_k, layers_1_heads_1_v, layers_1_heads_1_o,
        layers_1_first,     layers_1_second,    pointer_q,          pointer_k};
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < D; j++)
            compile_bank(rom.program[i][j], maps[i] + D * j);
    FILE *f = fopen("../ex77/build/circuit.tmp", "wb");
    if (!f || fwrite(&rom, sizeof rom, 1, f) != 1 || fclose(f))
        return 1;
    return rename("../ex77/build/circuit.tmp", "../ex77/build/circuit");
}
