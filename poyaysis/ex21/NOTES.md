# Ex21 — Compiling an argument permutation

Run `sh poyaysis/ex21/run.sh`. Use the ex04 CCG parser to check pairs for know and follow. Its lexicon requires the bare active form “Starbuck follow Ahab” here. “followed” is marked passive and failed as an active. Among all 24 permutations of the four input fields exactly one maps both passive surface tuples onto the active triples with polarity. It exchanges slots zero and two. Compile that permutation in ex14 and apply it independently across vocabulary channels.

“Starbuck is commanded by Ahab” yields (Ahab, command, Starbuck, 0). Reversing the nouns reverses the arguments. Across command and see, six ordered noun pairs and both polarities, the compiled permutation matched all 24 expected tuples. The unchanged order matched none. The held-out forms were excluded from permutation induction. Lemmas came from the existing lexicon. The test supplies the passive frame and detects “not” explicitly. Thus retaining a polarity bit is tested, learning negation is not.

A second permutation learned from two context updates carried governor forward and replaced corporation with hospital on the unseen triple. This uses already extracted slots. Discovering a construction from raw dialogue remains open.
