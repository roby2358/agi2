// Finite binary64 signal encoding. Only normal numbers and zero are supported.
#pragma once
#include "layout.h"
#include <assert.h>
typedef __uint128_t Wide;
#define SIGN (UINT64_C(1) << 63)
#define ONE (UINT64_C(1) << 52)
#define FRAC (ONE - 1)
#define LN2 UINT64_C(3196577161300663915)

static int power(Word a) { return (int)((a >> 52) & 2047) - 1023; }
static Word mantissa(Word a) { return ONE | (a & FRAC); }

static Word pack(Word sign, Wide bits, int scale) {
    if (!bits)
        return 0;
    Word high = bits >> 64;
    int top = high ? 127 - __builtin_clzll(high) : 63 - __builtin_clzll((Word)bits);
    int e = scale + top;
    if (top > 52) {
        int shift = top - 52;
        Wide half = (Wide)1 << (shift - 1);
        Wide tail = bits & ((half << 1) - 1);
        bits >>= shift;
        // Round to nearest, ties to even.
        if (tail > half || (tail == half && (bits & 1)))
            bits++;
        if (bits == 2 * ONE) {
            bits >>= 1;
            e++;
        }
    } else
        bits <<= 52 - top;
    assert(e >= -1022 && e <= 1023);
    return sign | ((Word)(e + 1023) << 52) | ((Word)bits & FRAC);
}

static Word plus(Word a, Word b) {
    if ((a & ~SIGN) < (b & ~SIGN)) {
        Word tmp = a;
        a = b;
        b = tmp;
    }
    int gap = power(a) - power(b);
    if (!(b & ~SIGN) || gap > 54)
        return a;
    Wide x = (Wide)mantissa(a) << gap, y = mantissa(b);
    return pack(a & SIGN, ((a ^ b) & SIGN) ? x - y : x + y, power(b) - 52);
}

// Shift and select a partial product for each set bit. No floating-point MAC.
static Word times(Word a, Word b) {
    if (!(a & ~SIGN) || !(b & ~SIGN))
        return 0;
    Wide x = mantissa(a), result = 0;
    for (Word mask = mantissa(b); mask; mask &= mask - 1)
        result += x << __builtin_ctzll(mask);
    return pack((a ^ b) & SIGN, result, power(a) + power(b) - 104);
}

static Word ratio(Word a, Word b) {
    assert(b & ~SIGN);
    if (!(a & ~SIGN))
        return 0;
    Wide num = (Wide)mantissa(a) << 56;
    Word den = mantissa(b);
    Wide quotient = num / den;
    if (num % den)
        quotient |= 1;
    return pack((a ^ b) & SIGN, quotient, power(a) - power(b) - 56);
}

static Word root(Word a) {
    assert(!(a & SIGN) && a);
    int e = power(a), odd = e & 1;
    Wide num = (Wide)mantissa(a) << (60 + odd);
    Wide r = 0;
    for (int i = 56; i >= 0; i--) {
        Wide trial = r | ((Wide)1 << i);
        if (trial * trial <= num)
            r = trial;
    }
    if (r * r < num)
        r |= 1;
    return pack(0, r, (e - odd) / 2 - 56);
}

// Transcendentals use 62 fractional bits and integer series on reduced intervals.
static Word fixed_product(Word a, Word b) { return ((Wide)a * b) >> 62; }
static Word exponential(Word x) {
    assert(!x || (x & SIGN));
    if (!(x & ~SIGN) || power(x) < -60)
        return UINT64_C(0x3ff0000000000000);
    int shift = power(x) + 10;
    assert(shift <= 20);
    Wide mag = shift < 0 ? mantissa(x) >> (-shift) : (Wide)mantissa(x) << shift;
    int k = mag / LN2;
    Word r = mag % LN2;
    Word term = UINT64_C(1) << 62, sum = term;
    for (int i = 1; term; i++) {
        term = fixed_product(term, r) / i;
        sum = (i & 1) ? sum - term : sum + term;
    }
    return pack(0, sum, -62 - k);
}

static Word logarithm(Word x) {
    assert(x && !(x & SIGN));
    Word m = mantissa(x);
    Word z = ((Wide)(m - ONE) << 62) / (m + ONE);
    Word z2 = fixed_product(z, z), sum = 0;
    for (int i = 1; z; i += 2) {
        sum += z / i;
        z = fixed_product(z, z2);
    }
    __int128 result = (__int128)power(x) * LN2 + 2 * sum;
    return result < 0 ? pack(SIGN, -result, -62) : pack(0, result, -62);
}
