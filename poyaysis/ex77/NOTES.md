# ex77 · Decompiling Daughter

## What we want to show

Can we recover an executable rule for a trained attention head? Can we
carry that rule through the whole model and reproduce Daughter's answers?
We kept the [ex76](../ex76/NOTES.md) checkpoint, weights and prediction
task fixed. This experiment studies representation. We made no attempt
to reduce storage or execution time.

## Results

**Daughter's first two heads distinguish every character.** Each head's
content score has three arguments. Hold two fixed at 月 (moon), vary
the third over the alphabet, and all 384 scores differ. This works in
all three roles in both heads. One counterexample per pair is enough
to rule out merging that pair when the goal is exact score preservation.

The distinctions also survive softmax. In the four-character input
`~月月月`, vary one of the three moons and measure the final query's
attention to the third character (index 2). Both heads produce 384
distinct probabilities for each choice of which moon to replace.
The smallest gap across all six sweeps exceeds 3.86e-7. This says
nothing about whether the final decoder uses all those distinctions.

**A lookup and integer program reproduced the next-character predictions.**
We compared 308,352 log probabilities at 803 positions in 12 prompts
against the original PyTorch and ex76 C implementations. All top choices
agreed with PyTorch. The largest absolute discrepancies were 8.0e-15
against PyTorch and 3.6e-15 against C. Of the C comparisons, 254,099
were numerically equal. This is numerical agreement on the test set.
We have no proof of bitwise equivalence on arbitrary poems.

For example, the prompt 我愛你，你愛我。我愛 (“I love you, you love me.
I love …”) gives 你 (“you”) 82.43%, 我 (“me”) 5.49%, and 。 3.10%.

## What became a lookup

The first layer reads one context-independent embedding per character.
A query at position t sees a key at j whose first 64 channels come from
j−1 and whose remaining 64 come from j. We can name the inputs by ID.

    a = character[t]
    b = character[j−1] if j > 0 else PAD
    c = character[j]
    score = table[head][a][b][c] + position[head][t][j]
    value = values[head][c]

[decompile.c](decompile.c) runs the floating-point reference offline.
It tabulates the scaled content score for each of 56,623,104 triples
per head plus 147,456 cases with a zero first half. PAD is distinct
from the poem marker and the unknown character. Causal masking and
position bias remain separate. The first layer no longer executes
query, key or value projections. Its output still depends on the
attention distribution over the whole prefix.

[test/tables.py](test/tables.py) independently computes the contributions
from both halves in PyTorch and checks every entry, including padding,
and every value channel. Across the two heads the maximum score
difference was 3.56e-15. See [tables.json](tables.json) for the six
witness gaps in query, previous-key and current-key order.

## What became bit operations

The second layer receives a different representation of 月 in different
contexts. A three-character address no longer determines its scores.
We preserved that dependency. [layout.h](layout.h) describes a program
of fixed wires. For each constant coefficient the decompiler records
a sign toggle, an exponent adjustment and the list of shifts corresponding
to its set significand bits. [logic.c](logic.c) uses XOR, AND and
shifted carries to execute those instructions. The sign bit also
implements the ReLU decision. Dynamic products use shift-and-add.
The copy path adds probabilities at equal character IDs.

[bits.h](bits.h) implements the necessary numerical operations on integer
words. It preserves the binary64 layout and four accumulation lanes of
ex76. Normalization uses integer division and square root. Exponential
and logarithm use range reduction and series with 62 fractional bits.
The supported domain is normal finite numbers and zero, with assertions
on range. The program uses integer arithmetic as well as Boolean gates.
The REPL converts the output log probabilities for display.

**This distinction matters.** We have recovered a finite relation for
first-layer addressing. The remaining shift programs still implement
weighted sums mathematically. Encoding their arithmetic in bits does
not reveal a grammar, semantic categories or a compact Boolean explanation
like ex74. We have not found such an explanation for the whole model.

## Replay

From this directory on x86-64 Linux, with the ex76 files, the repository
Python environment (PyTorch and NumPy), just and uv available, run

    just cc-run
    ./repl.py < example.txt
    just chat

The build regenerates the ex76 reference, extracts both tables and the
wire instructions, then tests the program and tables. The ignored
build/circuit file is 928,350,208 bytes. Allow room for a temporary
second copy on rebuild. The runner reads this file without the original
weights, PyTorch, a floating-point runtime for the model or a matrix
library. Its input is a byte count followed by 1–128 little-endian
16-bit IDs. Its output is 384 binary64 log-probability words per position.

The REPL reports the five leading next characters. The [tests](test/check.py)
cover every vocabulary ID, repeated tokens, unknown characters and
the 128-to-64 window reset. See [results.json](results.json).
