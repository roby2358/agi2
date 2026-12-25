#define main probe_main
#include "../probe.c"
#undef main

// Replay the modified graph with dense matrices to check every position.
static void parity(void) {
    daughter_init();
    mode = DISCRETE;
    const int n = 32;
    for (int t = 0; t < n; t++) ids[t] = (t * 13 + 7) % V;
    forward(n, 0);
    double reference[32][V];
    memcpy(reference, lp, sizeof reference);
    simulate(n, NULL, 0, 0);
    if (memcmp(reference, lp, sizeof reference)) exit(8);
}

int main(void) {
    int level;
    Program p;
    Row act, out;
    while (fread(&level, sizeof level, 1, stdin) == 1) {
        receive(&p, sizeof p);
        receive(act, sizeof act);
        execute(out, act, &p, level);
        send_data(out, sizeof out);
    }
    parity();
}
