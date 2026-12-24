---
language: zh
library_name: pytorch
pipeline_tag: text-generation
tags: [character-level, poetry, interpretability]
---
# Daughter (EIM1), checkpoint at step 400

The small Chinese poetry model described in OpenAI's report [Surprising agent behavior in EIM1](https://openai.com/index/surprising-agent-behavior-in-eim1/). The model was trained by the AI agents in that report, not by this account.

The weights were unpacked unchanged from the HTML of OpenAI's public [poetry sampler](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html) (SHA-256 of the page: `b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`). The page states no license, so none is given here.

| | |
|---|---|
| Numbers | 638,976 (float32); the page counts 491,520 as trainable |
| Vocabulary | 384 characters |
| Context | 128 characters |
| Layers | 2, each with 2 attention heads and 128 ReLU neurons |
| Output | next-character softmax over the vocabulary and the characters in the context (copying) |

## Use

```python
# pip install torch safetensors huggingface_hub
import sys
from huggingface_hub import snapshot_download
folder = snapshot_download("Sauers/daughter-eim1")
sys.path.insert(0, folder)
from daughter import Daughter

m = Daughter.load(folder)
print(m.generate("~今夜的月", 80, temperature=0.85, seed=0))   # ~ starts a poem
```

`daughter.py` is a PyTorch port of the page's JavaScript. On 1,800 positions, including texts longer than the context, its log-probabilities differ from the original code by at most 6e-7. The sampler's random numbers are different, so the same seed gives another poem than on the page.

The port and this card were written by Claude Opus 5.6.
