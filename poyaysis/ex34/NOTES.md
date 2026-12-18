# Ex34 — Choose questions for the final answer

Run python3 ask.py build then python3 ask.py. Six interpretations share three answers. Five binary questions have known unknown rates and 10% conditional error. Draw 4,000 latent cases with the same potential replies for every policy. Spend two questions. Margin separates the top two interpretations. Elimination estimates discarded count under truthful answers. Disagreement maximizes binary variance. Gain maximizes expected best answer mass one step ahead. Exhaustive planning looks two steps ahead.

Policy | exact winner set | wrong ≥.8 | below .8 | any unknown | any false reply
---|---|---|---|---|---
first, margin, disagreement (each)|2607|57|3117|2709|463
random|2955|191|2461|1957|536
elimination|2974|135|3002|1384|615
gain|3193|339|1302|1132|626
exhaustive|3266|275|1390|1645|584

policy.json reproduces exhaustive decisions for all sixteen starting and one-answer states. Ask index 3 first, then 2 on zero and 4 otherwise. The first two rivals both yield A. Distinguishing them can waste a question. More correct decisions also expose more confident errors than first missing. Confidence here assumes the true prior and noise model. The planning objective uses top mass, while evaluation counts tied predictions as misses.
