# Ex25 — How many of the words have neighbors?

Run `python3 run.py` here to replay the compiled index or `python3 run.py play in` to inspect a relation. Rebuilding with `python3 run.py --build` uses the local TinyStories samples/data00.json shard. The compressed index includes the input hash, vocabulary, directed triples, passage IDs and the extracted audit responses. It can be queried without the shard.

We took the primer's 3,000 words in frequency order from stories 2000–11999. Seven short English patterns extract surface relationships. For example, “play in the park” links play to park, witnessed in 170 distinct stories. Each story votes at most once per triple. We counted incoming and outgoing predicate types separately per word and measured weak connectivity.

| Vocabulary | Connected | Seen in two or more passages as endpoints | Isolated | Word and role pairs | Triples |
|---|---:|---:|---:|---:|---:|
| 1,000 | 933 | 907 | 67 | 4,364 | 17,043 |
| 3,000 | 2,714 | 2,538 | 286 | 10,817 | 32,634 |

All connected words belonged to one component at each size. Common pronouns and noisy matches can join unrelated stories. In particular the pattern for preferences groups wants and likes. These are candidate relations. A link alone says little about meaning. We checked six uses spanning three ambiguous words by hand, including a park versus parking a vehicle, a timepiece versus watching and playground equipment versus swinging. The index still conflates those senses.

## Can we use the links?

We hand-labelled 22 directed questions about passages from stories 0–20. The split excludes these stories from the index. This is a small development audit whose frames were visible during design. Given “play in what?”, park tops the list. Given “girl named what?”, the most frequent names cannot identify a particular girl.

At 1,000 words the expected answer appeared among the first three completions 9/22 times, versus 4/22 for predicate frequency alone. At 3,000 it was 10/22 versus 4/22. Reading the actual held-out passage and allowing any extracted answer raised coverage to 14 and 17 respectively. That last measure does not penalize extra answers. Failures included a missing name, a phrase boundary and uncovered predicates. Expanding the connected vocabulary helped far less than recovering the local context. This motivates discovering spans and preserving the identity of each situation.
