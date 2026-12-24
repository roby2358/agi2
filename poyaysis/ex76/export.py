"""Give C named offsets into this exact checkpoint and its UTF-8 alphabet."""

import hashlib
import json
from pathlib import Path

data = Path("model.safetensors").read_bytes()
if (
    hashlib.sha256(data).hexdigest()
    != "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
):
    raise ValueError("Expected the Daughter step 400 checkpoint")
start = 8 + int.from_bytes(data[:8], "little")
header = json.loads(data[8:start])
vocab = json.loads(Path("config.json").read_text())["vocab"]
assert len(set(vocab)) == len(vocab) == 384
print(
    "static const char *vocab[] = {",
    ", ".join(json.dumps(c, ensure_ascii=False) for c in vocab),
    "};",
)
print(f"enum {{ COUNT = {(len(data) - start) // 4} }};")
print("static double weights[COUNT];")
for key, item in header.items():
    if key != "__metadata__":
        print(
            f"#define {key.replace('.', '_')} (weights + {item['data_offsets'][0] // 4})"
        )
Path("build/weights").write_bytes(data[start:])
