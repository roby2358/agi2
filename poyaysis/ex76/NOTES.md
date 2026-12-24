# ex76 · Daughter in C

Can a single SIMD C program reproduce the step-400 Daughter poetry model?

## Try it

On x86-64 Linux with AVX2, run from this directory.

```sh
just cc-build
./build/daughter < example.txt
./build/daughter
```

Start a poem with `~今夜的月` or enter `~` alone. Each response contains
80 new characters at temperature 0.85. Type `/quit` to exit.

The build uses Python 3 to read the tensor offsets and alphabet, then
a C compiler (or Zig via uv). The executable embeds the original float32
weights and vocabulary. It runs without Python or external model files.

## First pass

[The C program](daughter.c) follows [the supplied PyTorch port](daughter.py).
It widens the weights to double precision at startup and computes the
word and descriptor contributions as in the reference. The dot product
uses four double lanes. Each step recomputes both layers over the full
visible window. Both heads read the same normalized input in each layer.

The first half of each key comes from the preceding character, with
zeros at the start. Vocabulary and copy scores share one softmax.
Repeated copies of a character contribute to the same output probability.
When the window fills, the next push retains 64 characters before adding
the new one.

## Check

`just cc-test` uses the repository's PyTorch environment and installs
safetensors locally under build/deps via uv. It compares all 384 log
probabilities at every visible position in 12 prompts, including the
entire alphabet in three blocks, repeated characters, unknown characters
and window resets. Across 803 positions (308,352 values), the largest
absolute difference was 7.11 × 10⁻¹⁵. The test allows 10⁻¹⁰.

The sampler excludes the unknown character and draws from the temperature-
adjusted probabilities using C rand() and a cumulative sum. PyTorch uses
torch.multinomial, so seeded poems can differ. See the [original model
card](README.md) for provenance and the absence of a stated license.
