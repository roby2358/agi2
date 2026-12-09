"""Fit one byte-level BPE vocabulary on the synthetic examples and Moby Dick."""

import argparse
import sys
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parent
sys.path.insert(0, str(ROOT / "semantic" / "src"))
from bpe_tokenizer import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    minimum = 256 + len(BPETokenizer.SPECIAL_TOKENS)
    if args.vocab_size < minimum:
        parser.error(f"--vocab-size must be at least {minimum}")

    sources = [DIRECTORY / "training.txt", ROOT / "samples" / "moby_dick_pg2701.txt"]
    texts = [path.read_bytes().decode("utf-8") for path in sources]
    tokenizer = BPETokenizer(vocab_size=args.vocab_size)
    tokenizer.fit(texts)
    output = DIRECTORY / "tokenizer.json"
    tokenizer.save_vocab(str(output))
    print(f"Saved {tokenizer.vocab_size} tokens to {output}")


if __name__ == "__main__":
    main()
