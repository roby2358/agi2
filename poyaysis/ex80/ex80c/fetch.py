from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "build/tang"
BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/"


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    manifest = ROOT / "sources.json"
    expected = json.loads(manifest.read_text()) if manifest.exists() else {}
    actual = {}
    for n in range(0, 10000, 1000):
        file = CACHE / f"poet.tang.{n}.json"
        if not file.exists():
            with urlopen(BASE + quote("全唐诗/" + file.name), timeout=30) as response:
                data = response.read()
            json.loads(data)
            file.write_bytes(data)
        actual[file.name] = sha256(file.read_bytes()).hexdigest()
    if expected and actual != expected:
        raise ValueError("Tang source changed. Check sources.json.")
    manifest.write_text(json.dumps(actual, indent=2) + "\n")


if __name__ == "__main__":
    main()
