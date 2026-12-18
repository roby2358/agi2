# Ex33 — Compare geometric and discrete evidence

Run ../../.venv/bin/python geometry.py build then repeat without build. For each of 300 seeds reuse the graph at 45% and 85% retention. Map four nodes injectively into four to six with added noise. Shortlist twelve by overlap on three relations, rank on three others and ask whether both endpoints of a new seventh-relation assertion transfer to their planted identities. No target assertion is used in scoring. Break ties by discovery order. Reject rank loss or zero total evidence. One-sided absence still counts against a map.

Development seeds 0–99 give geometric / exact endpoint set / Jaccard counts 146 / 136 / 146 of 200. Choose geometric on the tie. On 400 paired tests, bin by its own statistics.

Bin | n | geometric | exact | overlap
---|---|---|---|---
strength below .30 |151|88|71|88
higher |249|237|230|237
both endpoints sets populated below 40% |176|106|95|106
higher |224|219|206|219
margin below .03 |111|64|43|64
higher |289|261|258|261

For binary transported matrices squared difference counts mismatches. Dividing by combined energy gives (1−J)/(1+J) for Jaccard J. A monotone transformation explains the tie. In the saved example candidate zero has J=.5 and geometric score .423. linear.npz compiles left and right multiplication for the shortlist and reproduces the geometric scores. This does not test weighted edges, calibration or an independent candidate generator.
