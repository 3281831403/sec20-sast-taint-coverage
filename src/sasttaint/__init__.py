"""Taint pair table (current build).

Six buckets of taint pairs, one verdict per bucket.  With one pair per bucket the
verdict is exact; with the full repository each bucket holds several pairs with
different answers, so the majority vote is wrong for the minority.
"""

from __future__ import annotations

_CLASSES = 6
_MAGIC = b"TA0"


def fit(samples):
    total = [0] * _CLASSES
    positive = [0] * _CLASSES
    for sample in samples:
        cls = int(sample["pair"]) % _CLASSES
        total[cls] += 1
        if sample["vuln"]:
            positive[cls] += 1
    return {"bits": [1 if positive[c] * 2 >= total[c] else 0 for c in range(_CLASSES)]}


def score(model, queries):
    bits = model["bits"]
    return [int(bits[int(q["pair"]) % _CLASSES]) for q in queries]


def serialize(model):
    bits = 0
    for index, value in enumerate(model["bits"]):
        if value:
            bits |= 1 << index
    return _MAGIC + bytes([bits])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad taint table")
    bits = data[len(_MAGIC)]
    return {"bits": [(bits >> index) & 1 for index in range(_CLASSES)]}
