# Nine Squares, 214 Nonzero Weights: Compiling Provably Perfect Tic-Tac-Toe into a 2,362-Parameter Transformer

## Abstract

Almost everyone remembers the first time Tic-Tac-Toe broke open for them: the moment a child's game of scribbles on a diner napkin suddenly revealed its hidden skeleton—the fork, the opposite-corner trap, the quiet relief of realizing you never have to lose again. We ask what happens when that exact human clarity is placed directly into the weights of a transformer, without a single gradient step, without a lookup table, and without asking a neural network to rediscover geometry by brute-force trial and error.

We present `TicTacToeTransformer`, a 4-layer, LayerNorm-free, position-invariant PyTorch transformer (`d_model = 19`) containing **2,362 total parameters** (**214 nonzero weights**, **9.1% density**, ~9.2 KB in `float32`) that plays provably optimal Tic-Tac-Toe as both `X` and `O` directly from a 9-token board string (`1`–`9`, `X`, `O`). Every layer performs a recognizable act of spatial reasoning: Layer 0 listens to the whole board to infer whose turn it is and flips perspective in place; Layer 1 attends locally along each square's own row, column, and diagonals using $d_k = 2$ quadratic coordinate matching and base-4 signed line packing ($s = m - 4o + 12$); Layer 2 identifies forks and recycles dead scratch channels as a register file; and Layer 3 reuses Layer 1's tied line-attention projections to distinguish a single-fork block from a double-fork forcing defense. Exhaustive verification against an exact minimax oracle confirms **0 losses** and **100% minimax-optimal play** across every possible opponent game branch as both `X` and `O`, and **0 losing blunders** across all **4,520** reachable non-terminal board states (evaluated in 0.34 s).

---

## 1. Why Put a Child's Game Inside a Transformer?

If you have ever sat across a table from someone playing Tic-Tac-Toe, you know that the game is not really about memorizing 4,520 board positions. Nobody plays by carrying a dictionary of grids in their head. Instead, you learn to *see* the board: you notice who moved last, you glance along the rows, columns, and diagonals passing through an empty square, you feel the urgency of two marks in a row, and—if you have ever been caught by the opposite-corner trap—you remember the quiet sting of realizing your opponent has built *two* threats at once, and the relief of discovering that a forcing move on an edge breaks the spell.

Modern discourse around transformers often treats them as inscrutable weather systems: vast, billion-parameter clouds whose internal reasoning can only be guessed at from the outside. That framing can leave engineers, researchers, and curious readers feeling alienated from the very architecture reshaping their world. Compiling Tic-Tac-Toe into a transformer is, at first glance, absurd overkill—a neural network to solve a game a nine-year-old masters in an afternoon. Yet that contrast is precisely the point. Because every reader already holds the complete ground truth of Tic-Tac-Toe in their own lived intuition, a compiled Tic-Tac-Toe transformer turns the architecture completely transparent. When you can trace a fork defense from a human insight straight down to a single ReLU threshold and a single dot product, the transformer stops feeling like an alien oracle and starts feeling like what it really is: a small, lucid machine for parallel relational thought.

---

## 2. How Nine Squares See Each Other

A Tic-Tac-Toe board is presented to the model as a 9-token sequence from an 11-token vocabulary: `'1'`–`'9'` for empty squares, `'X'`, and `'O'`. There is no separate "whose turn is it?" prompt and no external game-tree search. A single forward pass returns 9 real-valued scores; `argmax` is the move.

### 2.1 Signed Grid Geometry and Residual Register Allocation (`d_model = 19`)

When a person looks at a 3$\times$3 grid, they do not experience square 5 as "index 4 in a 1D array." They experience it as the *center*—the meeting point of a row, a column, and both diagonals. We give each square that same native geometry in six coordinates:

$$(r, r^2, c, c^2, d_1, d_2), \qquad r, c \in \{-1, 0, +1\},$$

where $d_1 = \mathbb{I}(r = c)$ marks the main diagonal and $d_2 = \mathbb{I}(r = -c)$ marks the anti-diagonal. Notice how much of the game's strategic hierarchy is already encoded in $d_1 + d_2$: the center has $d_1 + d_2 = 2$, the four corners have $d_1 + d_2 = 1$, and the four edges have $d_1 + d_2 = 0$. Initializing the score channel with $4(d_1 + d_2)$ gives the board its natural positional gravity before a single layer runs.

Rather than expanding the residual stream every time a new intermediate quantity is computed, `TicTacToeTransformer` treats its 19-dimensional residual stream as a **register file**, clearing and reusing dead channels once downstream layers no longer need them:

| Channels | Dims | Symbol | Lifecycle Across Layers |
|---|---:|---|---|
| `0..5` | 6 | `r, r², c, c², d1, d2` | Permanent 2D signed board geometry (`pos_emb`) |
| `6..7` | 2 | `CH_ME, CH_OPP` | Initialized as `(is_X, is_O)` $\to$ swapped in-place to `(is_me, is_opp)` in Layer 0 |
| `8` | 1 | `CH_SCORE` | Running lexicographic move score (initialized to $4(d_1 + d_2)$ and $-500{,}000$ on occupied squares) |
| `9..12` | 4 | `CH_LINE[0..3]` | Layer 1 base-4 packed line sums $s_k$ $\to$ cleared in Layer 2 $\to$ Layer 3 `line_opp_fork[0..3]` |
| `13..16` | 4 | `CH_ME_OPEN[0..3]` | Layer 1 open-line flags for the player's own `(row, col, d1, d2)` |
| `17` | 1 | `CH_AUX` | Layer 0 `turn_O` $\to$ cleared $\to$ Layer 1 `opp_open_sum` $\to$ cleared $\to$ Layer 3 `tot_opp_forks` |
| `18` | 1 | `CH_OPP_FORK` | Layer 2 binary indicator: empty square creates an opponent fork |

There are **no `LayerNorm` modules** anywhere in the network. Preserving exact numerical scale allows integer piece counts, binary flags, and lexicographic move priorities to pass through residual additions without distortion.

---

## 3. Four Layers of Strategic Thought

Each of the four layers corresponds to one distinct question a human player asks when looking at the board.

### 3.1 Layer 0: *"Whose turn is it?"* (Perspective Switching)

A player sitting down at a board in progress does not need to be told whose turn it is; they simply count the `X`s and `O`s. Layer 0's single attention head sets $W_Q = W_K = 0$, attending uniformly ($1/9$) to all nine squares with value $V = 9(\text{is\_X} - \text{is\_O})$. Because `X` always moves first, this writes

$$\text{turn}_O = \operatorname{count}(X) - \operatorname{count}(O) \in \{0, 1\}$$

into `CH_AUX`. Layer 0's 3-unit ReLU FFN then performs an **in-place perspective swap** so every subsequent layer can reason symmetrically about *me* versus *my opponent*, regardless of whether the transformer is playing `X` or `O`:

$$\Delta = \operatorname{ReLU}(\text{is\_O} + \text{turn}_O - 1) - \operatorname{ReLU}(\text{is\_X} + \text{turn}_O - 1),$$

adding $+\Delta$ to channel 6 and $-\Delta$ to channel 7, while a third unit ($-\operatorname{ReLU}(\text{turn}_O)$) wipes `CH_AUX` clean for Layer 1.

### 3.2 Layer 1: *"What is happening along my lines?"* (Quadratic Matching & Base-4 Packing)

Every square belongs to at most four winning lines: its row, its column, and (if it lies on them) the main and anti-diagonals. Instead of broadcasting all eight global lines to every square, Layer 1 uses **four local-line heads** so each square listens *only* to its own row, column, and diagonals.

To match rows and columns in just **$d_k = 2$** dimensions (rather than 3-dim one-hot vectors), the row head projects $Q_i = \beta\sqrt{2}\,(2r_i, -1)$ and $K_j = (r_j, r_j^2)$, yielding the exact quadratic similarity:

$$\frac{Q_i \cdot K_j}{\sqrt{2}} = \beta\,(2 r_i r_j - r_j^2) = \beta\,\bigl(r_i^2 - (r_i - r_j)^2\bigr).$$

For a fixed query square $i$, $r_i^2$ is constant across all keys $j$, so the softmax (with $\beta = 60$) concentrates $1/3$ weight on the exact three squares sharing $r_j = r_i$ and $< e^{-60} \approx 10^{-26}$ elsewhere. The column head applies the identical identity to $(c, c^2)$; the two diagonal heads match $d_1$ and $d_2$ directly.

Even more compactly, each head packs **both** players' counts along line $k$ into a single scalar value channel ($d_v = 1$) via base-4 signed packing:

$$s_k = \text{me}_k - 4\,\text{opp}_k + 12 \in [0, 15].$$

Because an occupied square already carries a $-500{,}000$ score penalty, only lines containing at least one empty square ($\text{me}_k + \text{opp}_k \le 2$) can ever influence a legal move. Across all six such states, $s_k$ is completely lossless and strictly ordered:

| Line State $(\text{me}_k, \text{opp}_k)$ | Packed $s_k$ | Strategic Meaning | Single-ReLU Decoder (Layer 1 FFN) |
|---|---:|---|---|
| $(0, 2)$ | $4$ | Opponent threatens immediate win | $\text{blk}_k = \operatorname{ReLU}(-s_k + 5)$ $\to$ $+10{,}000$ to `CH_SCORE` |
| $(0, 1)$ | $8$ | Opponent open line (fork candidate) | $\text{opp\_open}_k = \operatorname{ReLU}(-s_k + 9)$ $\to$ summed into `CH_AUX` |
| $(1, 1)$ | $9$ | Contested / dead line | All four ReLUs $= 0$ |
| $(0, 0)$ | $12$ | Empty line | All four ReLUs $= 0$ |
| $(1, 0)$ | $13$ | My open line (fork / forcing candidate) | $\text{me\_open}_k = \operatorname{ReLU}(s_k - 12)$ $\to$ `CH_ME_OPEN[k]` |
| $(2, 0)$ | $14$ | Immediate winning move | $\text{win}_k = \operatorname{ReLU}(s_k - 13)$ $\to$ $+50{,}000$ to `CH_SCORE` |

Diagonal slots ($k \in \{2, 3\}$) include a $+30(d_k - 1)$ gate so squares off a diagonal contribute zero. All 16 FFN units are **100% position-invariant**: the exact same weights evaluate every square on the board.

### 3.3 Layer 2: *"Where are the forks?"* (Intersection & Register Clearing)

A fork is the moment a single move creates two simultaneous threats—the geometry of being pulled in two directions at once. Because Layer 1 already gave each square its own open-line counts, Layer 2 needs **no attention at all**—just an 8-unit position-invariant FFN:

- **My fork** (1 unit): $\operatorname{ReLU}\!\left(\sum_{k=0}^3 \text{me\_open}_k - 1 - 10(\text{is\_me} + \text{is\_opp})\right)$, writing $+2{,}000$ directly into `CH_SCORE`.
- **Opponent fork** (2 units, clamped to $\{0, 1\}$): $\operatorname{clamp}_{0,1}(\text{opp\_open\_sum} - 1 - 10(\text{is\_me} + \text{is\_opp}))$, written to `CH_OPP_FORK` (and $+12$ to `CH_SCORE` as a fallback).
- **Register clearing** (5 units): since `CH_LINE[0..3]` ($s_k \ge 0$) and `CH_AUX` ($\text{opp\_open\_sum} \ge 0$) are strictly non-negative, five $-\operatorname{ReLU}(\cdot)$ units zero them out cleanly for Layer 3.

### 3.4 Layer 3: *"Is this a trap?"* (Tied Line Attention & Double-Fork Defense)

Every seasoned Tic-Tac-Toe player remembers the opposite-corner trap: `O` takes the center (`5`), `X` takes `1` and `9`, and suddenly `X` threatens *two* forks at `3` and `7`. Blocking one corner hands `X` the other. The only survival move is an edge (`2`, `4`, `6`, or `8`)—creating a two-in-a-row threat whose forced reply square is *not* one of `X`'s fork squares.

Layer 3 resolves this with **five attention heads**: one uniform global head summing `CH_OPP_FORK` into `CH_AUX` (`tot_opp_forks`), plus four local-line heads whose $W_Q$ and $W_K$ matrices are **weight-tied directly to Layer 1**, summing `CH_OPP_FORK` along each square's own four lines into `CH_LINE[0..3]`. For any empty square on an open line $k$ (`me_open[k] = 1`), the line holds exactly two empty squares—this square and the forced reply square $r$—so whether the reply square is an opponent fork is simply $\text{opp\_fork}[r] = \text{line\_opp\_fork}_k - \text{opp\_fork}$.

Layer 3's 5-unit FFN then applies the two fork-defense rules directly into `CH_SCORE`:

1. **Unique opponent fork** (1 unit): $\operatorname{ReLU}\!\bigl(10(\text{opp\_fork} - 1) + (2 - \text{tot\_opp\_forks})\bigr) \to +1{,}000$. Fires if and only if $\text{opp\_fork} = 1$ and $\text{tot\_opp\_forks} = 1$.
2. **Safe forcing threat** (4 units, one per local line $k$):
   $$\operatorname{ReLU}\!\Bigl(20\bigl(\text{me\_open}_k - \text{is\_me} - \text{is\_opp} - 1\bigr) + 10\bigl(\text{opp\_fork} - \text{line\_opp\_fork}_k\bigr) + (\text{tot\_opp\_forks} - 1)\Bigr) \to +25.$$
   Fires if and only if $\text{tot\_opp\_forks} \ge 2$, the square is empty on an open line $k$, and the forced reply square is *not* an opponent fork.

Because every layer accumulates into `CH_SCORE` in strictly separated lexicographic tiers (occupied $-500{,}000$; win $+50{,}000$; block $+10{,}000$; my fork $+2{,}000$; unique-fork block $+1{,}000$; safe force $+25\text{–}800$; fallback fork $+12$; center $+8$; corner $+4$; edge $0$), the output of the transformer is simply `x[:, :, CH_SCORE]`.

---

## 4. Parameter Budget

Every parameter in `TicTacToeTransformer` is analytically compiled and frozen (`requires_grad = False`). Starting from a naive 8-line broadcast implementation (39,624 parameters), insisting on symmetry, quadratic geometry, base-4 packing, register reuse, and tied line attention compressed the model by **16.8$\times$** down to **2,362 total parameters**—of which only **214 weights are nonzero** (9.1%):

| Module | Configuration | Total Params | Nonzero Weights |
|---|---|---:|---:|
| `tok_emb` | `11 x 19` (`1`–`9`, `X`, `O`) | 209 | 4 |
| `pos_emb` | `9 x 19` (signed 2D geometry + positional prior) | 171 | 35 |
| `layer0.attn` | 1 global head (`d_k=1, d_v=1`) | 76 | 3 |
| `layer0.ffn` | `d_ff = 3` (in-place X/O swap + clear) | 117 | 12 |
| `layer1.attn` | 4 local-line heads (`d_k=2, d_v=1`, base-4 packed) | 468 | 28 |
| `layer1.ffn` | `d_ff = 16` (4 lines $\times$ 4 single-ReLU decoders) | 624 | 56 |
| `layer2.ffn` | `d_ff = 8` (my_fork, opp_fork, 5 register clears) | 312 | 30 |
| `layer3.attn` | 1 global + 4 line heads (`W_q, W_k` tied to Layer 1) | 190 | 10 |
| `layer3.ffn` | `d_ff = 5` (unique-fork block + 4 safe forcing threats) | 195 | 36 |
| **Total** | **4 layers, `d_model = 19`, 32 FFN units, 0 LayerNorms** | **2,362** | **214 (9.1%)** |

---

## 5. Exhaustive Verification

Tic-Tac-Toe is small enough that we do not have to settle for sampled win rates or anecdotal games; we can test the transformer against *every possible reality* of the game. We verify `TicTacToeTransformer` against a memoized exact minimax oracle in [test_ex07.py](../poyaysis/ex07/tests/test_ex07.py) (runtime: **0.34 s** on CPU):

1. **Exhaustive game-tree play as `X` and as `O`**: Playing against *every* legal opponent move sequence from the empty board, the transformer suffers **0 losses as `X`**, **0 losses as `O`**, makes **0 illegal moves**, and matches the exact minimax game-theoretic value on **100% of encountered states**—never missing a single forced win.
2. **All 4,520 reachable non-terminal states**: Evaluating all 4,520 reachable non-terminal boards in a single batched forward pass `(4520, 9)`—including arbitrary mid-game openings the transformer would never choose itself—yields **0 illegal moves** and **0 losing blunders** (never turning a winning or drawable state into a loss).
3. **Architecture audit**: Verified **0 `LayerNorm` modules** and **100% frozen parameters** (`requires_grad = False`).

---

## 6. What 214 Numbers Mean

It is easy to shrug at a solved game. Tic-Tac-Toe has been understood for generations; an `if/else` table can play it in fifty lines of code. So why does it matter that 214 nonzero weights inside a 2,362-parameter transformer can hold the entire strategy with zero training?

Because this small artifact quietly overturns a comforting myth we tell ourselves about neural networks: that intelligence inside a transformer is necessarily statistical, approximate, and vast. What we built here is none of those things. It is **exact**, **structural**, and fits in nine kilobytes—smaller than the icon on a phone screen. When we force ourselves to compress a problem into the smallest possible transformer, we are not playing a parlor trick; we are listening closely to the problem until its true symmetries speak back. The signed grid $(r, r^2, c, c^2)$, the base-4 line packing $m - 4o + 12$, the in-place perspective flip, and the register-allocated residual stream were not imposed by brute force—they are what remain when every unnecessary assumption is peeled away.

For anyone who has ever felt overwhelmed by the scale of modern AI, there is something deeply grounding in sitting down at a terminal, typing `1` and `9` to spring the oldest childhood trap in the book, and watching 214 frozen numbers calmly reply `2`. You know *why* it answered `2`. You can hold the entire mind of the machine in your head at once, see every line it saw, and recognize your own understanding reflected back in matrix multiplication. That is the promise of treating transformers not only as things we train in the dark, but as a medium in which human understanding can be written clearly, compactly, and with care.

---

## References

- Newell, A., & Simon, H. A. (1972). *Human Problem Solving*. Prentice-Hall. (Original strategic hierarchy for Tic-Tac-Toe.)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017.
- Source implementation, interactive REPL, and exhaustive minimax verification suite: [tictactoe_transformer.py](../poyaysis/ex07/tictactoe_transformer.py), [chat_ttt.py](../poyaysis/ex07/chat_ttt.py), [test_ex07.py](../poyaysis/ex07/tests/test_ex07.py).
