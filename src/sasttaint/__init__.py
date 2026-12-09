"""Taint pair table (per-flow build).

The legacy table folded every flow into one of six buckets via ``pair % 6`` and
cast a single bucket-level majority vote, so in the full repository several
flows with different answers shared one verdict and the minority was always
wrong.  This build keeps one bit per taint pair: each flow is judged only on
its own samples, which removes the cross-flow contamination while still
shipping inside the 16-byte payload ceiling (a 3-byte header plus one bit per
flow covers up to 104 flows; the widest shipped workload uses 54).
"""

from __future__ import annotations

_MAGIC = b"TA1"


def fit(samples):
    total = {}
    positive = {}
    for sample in samples:
        pair = int(sample["pair"])
        total[pair] = total.get(pair, 0) + 1
        if sample["vuln"]:
            positive[pair] = positive.get(pair, 0) + 1
    width = max(total) + 1 if total else 0
    bits = [0] * width
    for pair, count in total.items():
        # Per-flow majority vote; ties resolve to report, matching the slight
        # positive prior of the taint population.
        if positive.get(pair, 0) * 2 >= count:
            bits[pair] = 1
    return {"bits": bits}


def score(model, queries):
    bits = model["bits"]
    width = len(bits)
    preds = []
    for query in queries:
        pair = int(query["pair"])
        preds.append(int(bits[pair]) if 0 <= pair < width else 0)
    return preds


def serialize(model):
    out = bytearray(_MAGIC)
    acc = 0
    shift = 0
    for value in model["bits"]:
        if value:
            acc |= 1 << shift
        shift += 1
        if shift == 8:
            out.append(acc)
            acc = 0
            shift = 0
    if shift:
        out.append(acc)
    return bytes(out)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad taint table")
    bits = []
    for byte in data[len(_MAGIC):]:
        for shift in range(8):
            bits.append((byte >> shift) & 1)
    return {"bits": bits}
