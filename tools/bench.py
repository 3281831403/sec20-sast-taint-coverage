"""Benchmark the current build at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints measured quality and size next to both
acceptance thresholds, with a verdict per case.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import sasttaint as mod

QUALITY_MIN = 0.85
SIZE_MAX = 16

SCALES = {
    "small": [
        {"dist": 0, "kwargs": {"space": 6, "n_samples": 240, "n_queries": 120}},
    ],
    "large": [
        {"dist": 0, "kwargs": {"space": 42, "n_samples": 1300, "n_queries": 520}},
        {"dist": 2, "kwargs": {"space": 54, "n_samples": 1700, "n_queries": 680}},
        {"dist": 1, "kwargs": {"space": 48, "n_samples": 1500, "n_queries": 600}},
    ],
}


PAIRS_PER_CLASS = 8


def _truth_for(pair):
    return 1 if (pair * 7) % 13 < 7 else 0


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 48
    if n_samples is None:
        n_samples = space * 30
    if n_queries is None:
        n_queries = space * 12
    flip = (0.06, 0.09, 0.05, 0.08)[dist % 4]
    rng = random.Random(seed)

    def draw():
        pair = rng.randrange(space)
        label = _truth_for(pair)
        if rng.random() < flip:
            label = 1 - label
        return pair, label

    samples = []
    for _ in range(n_samples):
        pair, label = draw()
        samples.append({"pair": pair, "vuln": label})
    queries = []
    truth = []
    for _ in range(n_queries):
        pair, label = draw()
        queries.append({"pair": pair})
        truth.append(label)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = tn = 0
    for pred, want in zip(preds, truth):
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
        else:
            tn += 1
    if tp + fn == 0 or tn + fp == 0:
        return 0.0
    return 0.5 * (tp / float(tp + fn) + tn / float(tn + fp))



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    cases = SCALES[scale]
    print("scale=%s cases=%d" % (scale, len(cases)))
    bad = 0
    for index, case in enumerate(cases):
        dist = case["dist"]
        params = dict(case["kwargs"])
        seed = 7000 + 17 * index
        quality, size = measure(mod, seed, dist=dist, **params)
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        print(
            "  dist=%d space=%s quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                params.get("space", "-"),
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                "ok" if quality_ok and size_ok else "FAIL",
            )
        )
        if not (quality_ok and size_ok):
            bad += 1
    print("  summary: %d/%d cases pass" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
