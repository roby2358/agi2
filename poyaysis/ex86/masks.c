#include "../ex80/bridge.c"

// The generated copy here has mutable masks. The public executable stays frozen.
void select_mask(const unsigned char *pairs, const unsigned char *values) {
    memcpy(pair_exception[0], pairs, V*V);
    memcpy(value_exception[0], values, V);
}
