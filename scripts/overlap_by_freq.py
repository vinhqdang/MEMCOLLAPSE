"""Lexical overlap between each probe (question + answer) and the paraphrases present at frequency f.

A claim mentioned f times exposes paraphrases 1..f. If later paraphrases echoed the probe wording,
repeated claims would be easier to recognise from memory text for reasons other than retention.
Reports, per domain and f, the mean of the maximum content-word overlap coefficient.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
STOP = set("the a an of to in on at it is be and or by with must only not so that from too this "
           "was were are for our we you they which what who has have still about all at as".split())


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP}


def overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def main() -> None:
    for dom in ("heron", "city", "science", "product"):
        bank = json.loads((ROOT / "data" / f"claims_{dom}.json").read_text(encoding="utf-8"))
        row = []
        for f in (1, 2, 4):
            vals = [max(overlap(words(c["question"] + " " + c["answer"]), words(m))
                        for m in c["mentions"][:f]) for c in bank["claims"]]
            row.append(f"f{f}={mean(vals):.3f}")
        print(dom, " ".join(row))


if __name__ == "__main__":
    main()
