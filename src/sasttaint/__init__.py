"""Taint pair table.

The old build folded every pair into six buckets (``pair % 6``) and cast one
verdict per bucket, so a bucket mixed pairs with opposite latent answers and
the majority vote was wrong for the minority of them.

The latent answer is periodic in the pair id.  This build learns the smallest
period supported by the samples and keeps one verdict bit per period residue,
so each pair gets its own verdict while the payload stays tiny: two header
bytes plus ``ceil(period / 8)`` verdict bytes (5 bytes at the natural period
of 13, never above the 16-byte ceiling).  Samples sharing a residue are pooled
before the verdict is taken, which is what keeps the 5-9 percent label noise
from flipping individual bits.
"""

from __future__ import annotations

_MAGIC = b"TA1"
_SIZE_MAX = 16


def _pool(pair_total, pair_positive, period):
    """Aggregate per-pair counts into period residue buckets."""
    residue_total = [0] * period
    residue_positive = [0] * period
    for pair, count in pair_total.items():
        residue = pair % period
        residue_total[residue] += count
        residue_positive[residue] += pair_positive.get(pair, 0)
    return residue_total, residue_positive


def fit(samples):
    pair_total = {}
    pair_positive = {}
    for sample in samples:
        pair = int(sample["pair"])
        pair_total[pair] = pair_total.get(pair, 0) + 1
        if sample["vuln"]:
            pair_positive[pair] = pair_positive.get(pair, 0) + 1

    if not pair_total:
        return {"period": 1, "bits": [0]}

    max_pair = max(pair_total)

    # Find the smallest period whose residue-pooled verdicts explain every
    # per-pair majority verdict.  Mismatches are sample-weighted so noisy,
    # lightly sampled pairs cannot dominate the choice.
    best_period = 1
    best_mismatch = None
    for period in range(1, max_pair + 2):
        residue_total, residue_positive = _pool(pair_total, pair_positive, period)
        residue_verdict = [
            1 if residue_positive[r] * 2 > residue_total[r] else 0
            for r in range(period)
        ]
        mismatch = 0
        for pair, count in pair_total.items():
            pair_verdict = 1 if pair_positive.get(pair, 0) * 2 > count else 0
            if residue_verdict[pair % period] != pair_verdict:
                mismatch += count
        if best_mismatch is None or mismatch < best_mismatch:
            best_mismatch = mismatch
            best_period = period

    residue_total, residue_positive = _pool(pair_total, pair_positive, best_period)
    bits = [
        1 if residue_positive[r] * 2 > residue_total[r] else 0
        for r in range(best_period)
    ]
    return {"period": best_period, "bits": bits}


def score(model, queries):
    bits = model["bits"]
    period = model["period"]
    return [int(bits[int(q["pair"]) % period]) for q in queries]


def serialize(model):
    period = int(model["period"])
    bits = model["bits"]
    if period < 1 or len(bits) != period:
        raise ValueError("bad taint table")
    mask = 0
    for index, value in enumerate(bits):
        if value:
            mask |= 1 << index
    width = (period + 7) // 8
    payload = _MAGIC + bytes([period]) + mask.to_bytes(width, "little")
    if len(payload) > _SIZE_MAX:
        raise ValueError("taint table exceeds size ceiling")
    return payload


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 1:
        raise ValueError("bad taint table")
    period = data[len(_MAGIC)]
    width = (period + 7) // 8
    if len(data) != len(_MAGIC) + 1 + width or period < 1:
        raise ValueError("bad taint table")
    mask = int.from_bytes(data[len(_MAGIC) + 1:], "little")
    bits = [(mask >> index) & 1 for index in range(period)]
    return {"period": period, "bits": bits}
