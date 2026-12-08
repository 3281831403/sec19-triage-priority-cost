"""Print the triage quality and the artifact size of the current ranker build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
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

PROFILES = {
    "small": dict(features=3, groups=60, group_size=10),
    "large": dict(features=8, groups=60, group_size=10),
}


def make_workload(seed, features, groups, group_size, query_groups=20):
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


def run(scale):
    workload = make_workload(2037, **PROFILES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    total = 0.0
    for pred, wanted in zip(preds, workload["truth"]):
        total += len(set(pred) & set(wanted)) / len(wanted)
    quality = total / len(workload["truth"])
    print(f"scale={scale} features={PROFILES[scale]['features']} batches={PROFILES[scale]['groups']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()