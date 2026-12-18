# Ex43 · Can grounded examples yield a reversible grammar?

From poyaysis run `OMP_NUM_THREADS=1 ../.venv/bin/python ex43/run.py`. Only the final independent ex04 check uses the workspace ML dependencies. No gradient updates.

Use exactly 1,000 distinct surface tokens across the fixture. There are 961 labels drawn from named examples and the SOTA story vocabulary, 18 regular predicates in two inflections, and the, is, by. Treat story words as arbitrary names. The generator supplies controlled sentences and their directed edges. It supplies neither phrase boundaries nor construction labels to induction. Grounding is strong here. Edge fields have readable names, and each field must appear once as a contiguous span with at most a suffix added.

Align each field anywhere it matches. Count unambiguous templates with at least three examples. Among 3,200 sentences with 800 labels and 14 predicates, four templates survived. Shifting edges by 17 examples yielded none. See forms.json. For example, a passive reads fields 2, 1 with ed, 0 around is and by. Reversing the template generates text.

Reserve 161 labels and four predicate stems together. Repeat with chief before every held-out participant. Each test contains 644 sentences. The generated alternatives included the reference 644/644 in each test, given the named graph. This measures coverage across four choices, not choice of voice. Reading with the 14 familiar stems recovered zero. Providing all 18 stems recovered 322 unique correct answers and 322 ambiguous ones per test. Even the original sentences split 1,600/1,600. The bare template can swallow both articles as parts of the names.

Finally, compare the learned reader with ex04 on 24 independent bare passive sentences over three proper names and four verbs in the CCG lexicon. All 24 directed triples agreed. The grammar never sees the CCG analysis. This check covers a narrow overlap, with familiar verbs.

Next try resolving the ambiguity using the construction itself. Can we dispense with the supplied list of new verbs without accepting arbitrary strings?
