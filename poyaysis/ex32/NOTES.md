# Ex32 — Share reversible corrections and isolate exceptions

Run ../../.venv/bin/python share.py build then ../../.venv/bin/python share.py. Fit an SVD basis to fifteen ex31 output updates in separate synthetic conversations, interpolating three row swaps with varying strength. Project three withheld changes. Compare under the same 252-scalar ceiling, excluding common dependencies, test goals and serialization overhead.

Separate rank-one factors use 252 scalars and recover 72/72 winners. Three dense directions and coefficients use 174 and recover 70/72. Both withheld familiar swaps reconstruct exactly within tolerance. Swapping rows 2 and 3 involves a new row and leaves error 1.7724. A compile-time residual check diverts that conversation to exceptions.npz, recovering all vectors for 206 slots counting one slot per mask bit. Best batch times here were 5.9, 5.5 and 11.4 microseconds respectively. Tiny NumPy calls make these illustrative.

Zeroing six codes dependent on one synthetic fact restores their base responses and changes zero other vectors. Restoring the codes reproduces every prior score. bank.npz stores the fixed basis, codes and dependency mask. The exceptional case is independent. These deliberately repeated edits favor compression and the hybrid pays dispatch overhead.
