# ex102 · One space for five relations

**Hypothesis.** Sharing 64 coordinates across incoming and outgoing relations will improve paired continuation assignment over ex101. Check separately whether better reconstruction improves unseen endings.

[Poem](POEM.md) · [Protocol](../ex101/NOTES.md) · [Measurements](results.json)

Stack five matrices and their transposes horizontally, giving each equal
squared norm. Use symmetric eight-word PPMI, successor probabilities,
two-step probabilities, overlap of successor distributions (dot product
with diagonal removed) and ex100's pooled change in predicted continuation
after reading a word. Use the leading 64 left singular directions. Keep
the next 64 as candidates for ex103 only.

**The shared basis preserved more operator energy and lost assignment
accuracy.** The sum of squared compressed norms rose from 0.738 to
3.081 out of 5. Relative intertwining error fell from 0.7194 to 0.1234.
Assignment fell to 58.52%, down 3.99 points (95% paired interval
−6.58 to −1.25). Unseen pairs without copies fell to 52.86%, down
8.73 points. The intended bridge ranked first 3/8 times versus 5/8
in ex101. Mapped materials fell from 25 to 16 of 28 for dirt and
from 23 to 14 for soil. Equal energy across relations gives no guarantee
that the directions they share distinguish the candidate words.
