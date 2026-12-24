"""Disjoint evaluation streams for head-specific table sharing."""

from fresh import generate

if __name__ == "__main__":
    generate(["fresh", "shuffled", "probe"], "mapped", "noise", 8070)
