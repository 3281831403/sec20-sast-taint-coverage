"""Public acceptance tests for sec20-sast-taint-coverage.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import sasttaint as mod

QUALITY_MIN = 0.85
SIZE_MAX = 16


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

def test_mixed_taint_flows():
    _assert_balanced(81, dist=0, space=42)

def test_noisy_taint_flows():
    _assert_balanced(82, dist=1, space=48)

def test_dense_taint_flows():
    _assert_balanced(83, dist=2, space=54)

def test_wide_taint_flows():
    _assert_balanced(84, dist=3, space=48, n_samples=2200, n_queries=900)

def test_taint_table_is_stable():
    first = measure(mod, 85, dist=1, space=42)
    second = measure(mod, 85, dist=1, space=42)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
