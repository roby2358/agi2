// Runtime. All signals including outputs are integer bit patterns.
#include "bits.h"
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const Circuit *net;
static Signals x[128], h[128], update[128], key[128], value[128];
static unsigned short ids[128];

// Preserve the four reduction lanes of the reference circuit.
static Word reduce(const Word *a, const Word *b) {
    Word lane[4] = {0};
    for (int i = 0; i < 128; i++)
        lane[i & 3] = plus(lane[i & 3], times(a[i], b[i]));
    return plus(plus(plus(lane[0], lane[1]), lane[2]), lane[3]);
}

static Word execute(const Bank bank, const Word *in) {
    Word lane[4] = {0};
    for (int j = 0; j < 128; j++) {
        if (!(in[j] & ~SIGN))
            continue;
        const Wire *op = &bank[j];
        Wide data = mantissa(in[j]), bits = 0;
        for (int i = 0; i < op->count; i++) {
            Wide carry = data << op->shifts[i];
            while (carry) {
                Wide next = (bits & carry) << 1;
                bits ^= carry;
                carry = next;
            }
        }
        Word sign = (in[j] & SIGN) ^ (op->invert ? SIGN : 0);
        lane[j & 3] = plus(lane[j & 3], pack(sign, bits, power(in[j]) + op->offset));
    }
    return plus(plus(plus(lane[0], lane[1]), lane[2]), lane[3]);
}

static void route(Word *out, int index, const Word *in) {
    for (int i = 0; i < 128; i++)
        out[i] = execute(net->program[index][i], in);
}

static void norm(Word *out, const Word *in) {
    Word mean = ratio(reduce(in, in), UINT64_C(0x4060000000000000));
    Word scale = root(plus(mean, UINT64_C(0x3eb0c6f7a0b5ed8d)));
    for (int i = 0; i < 128; i++)
        out[i] = ratio(in[i], scale);
}

static Word order(Word a) { return a & SIGN ? ~a : a ^ SIGN; }
static void distribution(Word *a, int n) {
    Word max = a[0], total = 0;
    for (int i = 1; i < n; i++)
        if (order(a[i]) > order(max))
            max = a[i];
    for (int i = 0; i < n; i++) {
        a[i] = exponential(plus(a[i], max ^ SIGN));
        total = plus(total, a[i]);
    }
    for (int i = 0; i < n; i++)
        a[i] = ratio(a[i], total);
}

static void contextual(Word *scores, int t, int block, int pos) {
    Signals query, pair = {0};
    route(query, block, h[t]);
    route(key[t], block + 1, h[t]);
    for (int j = 0; j <= t; j++) {
        if (j)
            memcpy(pair, key[j - 1], 64 * sizeof(Word));
        memcpy(pair + 64, key[j] + 64, 64 * sizeof(Word));
        Word content = ratio(reduce(query, pair), UINT64_C(0x4026a09e667f3bcd));
        scores[j] = plus(content, net->position[pos][t][j]);
    }
}

static void lookup(Word *scores, int t, int head) {
    const Table *table = &net->lookup[head];
    memcpy(value[t], table->value[ids[t]], sizeof(Signals));
    for (int j = 0; j <= t; j++) {
        int previous = j ? ids[j - 1] : 384;
        Word content = table->score[ids[t]][previous][ids[j]];
        scores[j] = plus(content, net->position[head][t][j]);
    }
}

static void attend(int n, int layer, int head) {
    int block = head ? Q1 : Q0;
    for (int t = 0; t < n; t++) {
        Signals a, mix = {0}, result;
        if (layer == 0)
            lookup(a, t, head);
        else {
            contextual(a, t, block, head);
            route(value[t], block + 2, h[t]);
        }
        distribution(a, t + 1);
        for (int j = 0; j <= t; j++)
            for (int i = 0; i < 128; i++)
                mix[i] = plus(mix[i], times(a[j], value[j][i]));
        route(result, layer ? block + 3 : OUT0 + head, mix);
        for (int i = 0; i < 128; i++)
            update[t][i] = plus(update[t][i], result[i]);
    }
}

static void residual(int t, int up) {
    Signals act, result;
    for (int i = 0; i < 128; i++)
        x[t][i] = plus(x[t][i], update[t][i]);
    norm(h[t], x[t]);
    route(act, up, h[t]);
    for (int i = 0; i < 128; i++)
        if (act[i] & SIGN)
            act[i] = 0;
    route(result, up + 1, act);
    for (int i = 0; i < 128; i++)
        x[t][i] = plus(x[t][i], result[i]);
}

static void predict(int t) {
    Word both[512], copy[384] = {0};
    norm(h[t], x[t]);
    for (int i = 0; i < 384; i++)
        both[i] = plus(execute(net->output[i], h[t]), net->bias_words[t][i]);
    contextual(both + 384, t, PQ, 2);
    distribution(both, 385 + t);
    for (int j = 0; j <= t; j++)
        copy[ids[j]] = plus(copy[ids[j]], both[384 + j]);
    for (int i = 0; i < 384; i++)
        both[i] = logarithm(plus(both[i], copy[i]));
    fwrite(both, sizeof(Word), 384, stdout);
}

static void run(int n) {
    for (int t = 0; t < n; t++)
        memcpy(x[t], net->input[ids[t]], sizeof(Signals));
    for (int l = 0; l < 2; l++) {
        memset(update, 0, sizeof update);
        if (l)
            for (int t = 0; t < n; t++)
                norm(h[t], x[t]);
        attend(n, l, 0);
        attend(n, l, 1);
        for (int t = 0; t < n; t++)
            residual(t, l ? UP1 : UP0);
    }
    for (int t = 0; t < n; t++)
        predict(t);
}

int main(void) {
    int fd = open("build/circuit", O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size != (off_t)sizeof(Circuit))
        return 1;
    net = mmap(NULL, sizeof(Circuit), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (net == MAP_FAILED)
        return 1;
    int n;
    while ((n = getchar()) != EOF) {
        if (n < 1 || n > 128 || fread(ids, sizeof(*ids), n, stdin) != (size_t)n)
            return 2;
        for (int i = 0; i < n; i++)
            if (ids[i] >= 384)
                return 2;
        run(n);
        if (fflush(stdout))
            return 3;
    }
    return 0;
}
