// Boolean lowering of ex72 for its fixed schema. Each bit represents a byte position.
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 Mask;

static inline Mask positions(const unsigned char *line, char c) {
#ifdef __AVX512BW__
    __m512i needle = _mm512_set1_epi8(c);
    Mask low = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(line), needle);
    Mask high = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(line + 64), needle);
    return low | (high << 64);
#else
    Mask result = 0;
    __m128i needle = _mm_set1_epi8(c);
    for (int i = 0; i < 128; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(line+i));
        result |= (Mask)_mm_movemask_epi8(_mm_cmpeq_epi8(v,needle)) << i;
    }
    return result;
#endif
}

static inline Mask first_quote(Mask *remaining) {
    Mask bit = *remaining & (0 - *remaining);
    *remaining ^= bit;
    return bit;
}

static inline unsigned features(const unsigned char *line) {
    Mask quotes = positions(line, '"');
    Mask matches[7];
    #include "cache/literals.h"
    unsigned result = 0;
    for (int slot = 0; slot < 4; slot++) {
        Mask key = first_quote(&quotes);
        first_quote(&quotes);
        Mask value = first_quote(&quotes);
        first_quote(&quotes);
        for (int v = 0; v < 5; v++) {
            unsigned bound = ((key & matches[v < 2 ? 0 : 1]) != 0)
                           & ((value & matches[2+v]) != 0);
            result |= bound << v;
        }
    }
    return result;
}

// Caller supplies valid NDJSON. Framing and the reduction are timed too.
int packed(const unsigned char *data, size_t size, uint32_t *totals, unsigned char *rows) {
    const unsigned char *end = data + size;
    int n = 0;
    totals[0] = totals[1] = 0;
    while (data < end) {
        const unsigned char *stop = memchr(data, '\n', end-data);
        if (!stop) stop = end;
        if (stop == data || stop-data > 128 || n >= 64) return -1;
        unsigned char record[128] = {0};
        memcpy(record, data, stop-data);
        unsigned bits = features(record);
        rows[n++] = bits;
        #include "cache/readout.h"
        if (stop == end) break;
        data = stop+1;
    }
    return n;
}
