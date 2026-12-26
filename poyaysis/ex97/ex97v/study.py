from relation import experiment
from pathlib import Path
import json

r = experiment()
Path(__file__).with_name("results.json").write_text(
    json.dumps(r, indent=2, allow_nan=False) + "\n"
)
print(r["losses"], r["selected"], r["action_swap"])
for k, v in r["panels"].items():
    print(k, v[r["selected"]])
