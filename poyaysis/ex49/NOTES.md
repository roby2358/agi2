# Ex49 · Can a grammar ask which interpretation is right?

**Yes, if the available questions can expose the difference.** In [ex48](../ex48/NOTES.md), three interpretations gave the same answers to 29 ordinary sentences. Here the learner recognizes that asking about those sentences again cannot decide between them. In a miniature language with an observable change of meaning, it finds a separating question.

Run `python3 poyaysis/ex49/ask.py` from the repository root. Try Ahab then report, or Starbuck alone. Enter unknown to keep the remaining possibilities. This is a standalone experiment. It needs only Python and the compiled questions.json.

## What could the learner ask?

Start with “Ishmael reports to Starbuck.” In our experimental language the marker *to* can rename symbols present in the expression it acts on. We supply a generator of possible substitutions and the sentence frame. The learner searches their combinations. The marker in ordinary ex48 sentences left everything unchanged.

The best full-event probe changes report to warn and Starbuck to Ahab. Ask which event the speaker intended.

| Where the marker acts | Observable result |
|---|---|
| On the predicate before it has a recipient | Ishmael warns Starbuck |
| On the recipient alone | Ishmael reports to Ahab |
| On the predicate after it has a recipient | Ishmael warns Ahab |

These are predictions of the same three ex48 computations. The simulated teacher separately implements a policy on final graph fields. We run each policy in turn. The selector sees candidate predictions before asking and learns only the requested part of the teacher's reply.

Restrict the learner to asking about one field at a time. It first changes Starbuck to Ahab and asks who receives the report. If the speaker says Starbuck, only the first reading survives. If the speaker says Ahab, the learner needs another question. It changes just report to warn and asks which action occurred. The answer report selects the second reading, warn the third.

## Method and observations

1. Rebuild with `OMP_NUM_THREADS=1 .venv/bin/python poyaysis/ex49/build.py`. Reload the ex48 heads and derive the three survivors from the two original grounded sentences. Evaluate each on all six ordered participant pairs, three action changes including identity and seven name changes including identity. Save the 126 prediction sets, ordinary controls and separate transfer cases. No gradient updates.
2. Run `python3 poyaysis/ex49/check.py` in a fresh process. The selector maximizes entropy of predicted answers under equal weights and deterministic replies. Break ties by fewer substitutions, then prefer distinct participants and keep enumeration order. Stop at zero information or one survivor.
3. Of 126 complete-event probes, 30 produced one prediction, 72 split the candidates into two groups and 24 separated all three. The chosen probe resolved each hidden policy in one reply. Uniform random selection resolved **144/378** equally weighted question-policy pairs (38.1%). This is exact enumeration. A two-group split resolves only its singleton.
4. With separate action and recipient questions, the three policies took 1, 2 and 2 answers. The same bounds held with each of the six participant pairs in isolation. With recipient questions alone, two policies stay tied after one answer. With only the 29 ordinary examples or only subject questions, the selector abstains immediately.
5. After identification, each policy predicted all 72 held-out events (24 ordered triples of new names × three new action substitutions). The derivation stays fixed while the semantic inputs change. Switching the teacher's policy without warning after identification gave zero matches on those deliberately distinguishing cases.

## Limits

This tests active discrimination in a supplied space of interventions. We designed the marker, available edits, sentence frame, question wording and three teacher policies. The learner chose the edits and the observable field. It did not invent a new English construction or establish the meaning of English *to*. The answers are noiseless and the intended policy is among the candidates. No amount of questioning within an indistinguishable set can supply the missing grounding.

The next test would be to find an existing construction in grounded language that already produces this disagreement, without adding a marker.
