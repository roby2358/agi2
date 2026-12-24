#pragma once
#include <stdint.h>
typedef uint64_t Word;
typedef Word Signals[128];

// A truth table for each (query, previous key, current key). 384 means padding.
typedef struct {
    Word score[384][385][384];
    Signals value[384];
} Table;
// One constant product becomes a sign toggle, exponent offset and shift list.
typedef struct {
    int16_t offset;
    uint8_t invert, count, shifts[53];
} Wire;
typedef Wire Bank[128];
typedef struct {
    Signals input[384];
    Bank output[384];
    Word bias_words[128][384], position[3][128][128];
    Table lookup[2];
    Bank program[16][128];
} Circuit;
enum { OUT0, OUT1, UP0, DOWN0, Q0, K0, V0, O0, Q1, K1, V1, O1, UP1, DOWN1, PQ, PK };
