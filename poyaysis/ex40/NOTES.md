# ex40 · Does a large lead help?

Run `ex37/run.sh ../ex40/selective.py` from poyaysis. Reuse ex39's pair mask. Test two simple gates on the first 750 probes then the next 750. A lead means positive support and at least twice the second vote (including an absent runner-up). Agreement means the vote and global degree select the same unknown destination. No fitted parameters.

| Gate | Exploratory top one | Validation top one | Degree on same validation cases |
|---|---:|---:|---:|
|All|81/750|97/750|65/750|
|Lead|12/28|14/27|13/27|
|Agreement|28/185|45/211|45/211|
|Both|9/19|12/21|12/21|
|Lead without agreement|3/9|2/6|1/6|

Validation produced 749 suggestions. A large lead selected just 3.6% of cases. Most of its apparent advantage also accrued to the popularity baseline on this subset. Only six validation cases distinguished those systems under the gate. We have little evidence for an independent reliability signal.

For skipping is fun the vote was 1.87 against 0.83 and recovered the masked text. For door is broken the vote was 2.30 against 1.10 but the hidden word was tight. A mismatch need not be false. Show the competition and witnesses, avoid a confidence percentage. Test again on the last split at both scales.
