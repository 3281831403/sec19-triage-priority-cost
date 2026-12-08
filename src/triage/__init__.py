"""Incident triage ranker over categorical features.

The ranker fits a ridge estimate of the incident priority on every feature
cell (eight attributes times five values = forty cells) and stores the full
table as signed sixteen bit integers in fixed cell order, so no per-cell
index bytes are needed.  Earlier builds kept only the first sixteen cells,
which silently dropped whole attributes once the feature set grew past three
attributes and pushed top-three precision below the acceptance floor.

Missing or out-of-range attribute values contribute nothing: an event with an
unknown value is never promoted over an event whose value was observed, which
keeps the ordering conservative when intake data is incomplete.
"""

import struct

WIDTHS = (5, 5, 5, 5, 5, 5, 5, 5)
DIM = sum(WIDTHS)
_MAGIC = b"TR2"
_RIDGE = 0.01
_UNIT = 0.001
_INT16_MIN = -32768
_INT16_MAX = 32767


def _cells(features):
    """Map an event's feature values to global cell indices.

    Missing (``None``), non-numeric and out-of-range values are skipped, so the
    corresponding attribute contributes the neutral weight of zero instead of
    being clamped onto a real cell.
    """
    cells = []
    base = 0
    for value, width in zip(features, WIDTHS):
        if value is not None:
            try:
                slot = int(value)
            except (TypeError, ValueError):
                slot = -1
            if 0 <= slot < width:
                cells.append(base + slot)
        base += width
    return cells


def _solve(matrix, target):
    n = len(target)
    rows = [list(matrix[i]) + [target[i]] for i in range(n)]
    for col in range(n):
        pivot = col
        best = abs(rows[col][col])
        for row in range(col + 1, n):
            probe = abs(rows[row][col])
            if probe > best:
                best = probe
                pivot = row
        rows[col], rows[pivot] = rows[pivot], rows[col]
        lead = rows[col][col]
        if abs(lead) < 1e-12:
            continue
        inverse = 1.0 / lead
        for j in range(col, n + 1):
            rows[col][j] *= inverse
        for row in range(n):
            if row == col:
                continue
            factor = rows[row][col]
            if factor == 0.0:
                continue
            source = rows[col]
            host = rows[row]
            for j in range(col, n + 1):
                host[j] -= factor * source[j]
    return [rows[i][n] for i in range(n)]


def fit(samples):
    gram = [[0.0] * DIM for _ in range(DIM)]
    moment = [0.0] * DIM
    for item in samples:
        cells = _cells(item["features"])
        value = float(item["relevance"])
        for i in cells:
            moment[i] += value
            line = gram[i]
            for j in cells:
                line[j] += 1.0
    for i in range(DIM):
        gram[i][i] += _RIDGE
    weights = _solve(gram, moment)
    # Fixed cell order keeps the serialized artifact deterministic regardless
    # of the order in which samples arrived.
    entries = []
    for cell in range(DIM):
        unit = int(round(weights[cell] / _UNIT))
        if unit < _INT16_MIN:
            unit = _INT16_MIN
        elif unit > _INT16_MAX:
            unit = _INT16_MAX
        entries.append((cell, unit))
    return {"entries": entries}


def score(model, queries):
    weights = [0] * DIM
    for cell, unit in model["entries"]:
        weights[cell] = unit
    out = []
    for group in queries:
        scored = []
        for index, features in enumerate(group):
            total = sum(weights[cell] for cell in _cells(features))
            scored.append((-total, index))
        scored.sort()
        out.append([index for _, index in scored[:3]])
    return out


def serialize(model):
    units = [0] * DIM
    for cell, unit in model["entries"]:
        units[cell] = unit
    # Fixed layout: one signed 16-bit weight per cell, no index bytes.
    return _MAGIC + struct.pack(">H", DIM) + struct.pack(">%dh" % DIM, *units)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported triage artifact")
    count = struct.unpack(">H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    start = len(_MAGIC) + 2
    if len(data) < start + count * 2:
        raise ValueError("truncated triage artifact")
    if count > DIM:
        raise ValueError("triage artifact exceeds model width")
    units = struct.unpack(">%dh" % count, data[start:start + count * 2])
    entries = [(cell, units[cell]) for cell in range(count)]
    return {"entries": entries}
