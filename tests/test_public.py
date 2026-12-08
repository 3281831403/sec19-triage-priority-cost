"""Public acceptance tests for sec19-triage-priority-cost.

Every test builds deterministic incident batches, fits the priority table,
serializes it, restores it and ranks unseen batches through the restored copy.
Each test asserts the top three priority precision floor and the serialized
size ceiling together.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import triage as mod

QUALITY_MIN = 0.85
SIZE_MAX = 150

WIDTHS = (5, 5, 5, 5, 5, 5, 5, 5)
TRUE = (
    (3.1, 2.2, 1.1, 0.1, -1.4),
    (2.8, 1.9, 0.9, -0.2, -1.6),
    (3.3, 2.4, 1.3, 0.3, -1.2),
    (2.6, 1.7, 0.7, -0.4, -1.8),
    (3.0, 2.1, 1.0, 0.0, -1.5),
    (2.9, 2.0, 1.2, 0.2, -1.3),
    (3.2, 2.3, 1.4, 0.4, -1.1),
    (2.7, 1.8, 0.8, -0.3, -1.7),
)


def make_workload(seed, features=8, groups=60, group_size=10, query_groups=20):
    rnd = random.Random(seed)
    widths = WIDTHS[:features]
    tables = TRUE[:features]

    def make_doc():
        return [rnd.randrange(width) for width in widths]

    def relevance(row):
        return sum(table[value] for table, value in zip(tables, row))

    samples = []
    for _ in range(groups):
        for _ in range(group_size):
            doc = make_doc()
            samples.append({"features": doc, "relevance": relevance(doc)})
    queries = []
    truth = []
    for _ in range(query_groups):
        docs = [make_doc() for _ in range(group_size)]
        scores = [relevance(doc) for doc in docs]
        order = sorted(range(group_size), key=lambda i: (-scores[i], i))
        queries.append(docs)
        truth.append(order[:3])
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, wanted in zip(preds, truth):
        total += len(set(pred) & set(wanted)) / len(wanted)
    return total / len(truth)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every batch"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"top three precision {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_triage():
    assert_balanced(9301)


def test_second_seed():
    assert_balanced(9302, groups=70)


def test_third_seed():
    assert_balanced(9303, group_size=12)


def test_deterministic_roundtrip():
    workload = make_workload(9304)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored ranker must order identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"top three precision {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_fourth_seed():
    assert_balanced(9305, groups=80, query_groups=24)