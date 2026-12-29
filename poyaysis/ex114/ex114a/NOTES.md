# ex114a · The common direction

Does removing the typical forecast learned from construction prefixes restore passage specificity? Keep the KL budget.

## Result

At 0.15 nats, subtract the score of the normalized prediction at the
average construction context. The adjusted forecast gained 0.00897
against unrelated poems and 0.00433 against shuffled lines. It saved
−0.0278 bits per observed word. The comparison with the raw passive
topic included zero. This motivates learning the difference directly.

[Measurements](results.json) · [Protocol](../NOTES.md) · [Poem](POEM.md)
