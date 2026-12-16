"""Exact cosine ranking over in-memory embeddings.

numpy is not a dependency: where it is installed it narrows the rows down to those that can
be among the first, and the scores are then worked out on these as they always were. A
ranking is therefore the same, score for score, with numpy and without it. It is imported
only once embeddings are ranked, so a store that searches words alone never loads it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from operator import mul

_NO_LENGTH = 1e-9  # the length a zero vector is divided by


def _length(vector: Sequence[float]) -> float:
    return math.sqrt(sum(map(mul, vector, vector))) or _NO_LENGTH


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b)) / (_length(a) * _length(b))


class DenseRows:
    """Embeddings by row number, ranked by cosine; what a query does not change is kept."""

    def __init__(self, rows: Iterable[tuple[int, Sequence[float]]]):
        held = [(row, vector) for row, vector in rows if vector]
        self._rows = [row for row, _ in held]
        self._vectors = [vector for _, vector in held]
        self._unit = self._unit_rows()
        self._lengths = None if self._unit is not None else [_length(v) for v in self._vectors]

    def _unit_rows(self):
        """Every row at length one, or None where they do not make a matrix of plain numbers."""
        if len({len(v) for v in self._vectors}) != 1:
            return None
        try:
            import numpy
        except ImportError:
            return None
        with numpy.errstate(all="ignore"):
            matrix = numpy.array(self._vectors, dtype=numpy.float32)
            lengths = numpy.sqrt(numpy.einsum("ij,ij->i", matrix, matrix, dtype=numpy.float64))
            matrix /= numpy.maximum(lengths, _NO_LENGTH)[:, None]
        return matrix if matrix.ndim == 2 and numpy.isfinite(matrix).all() else None

    def _near(self, query: Sequence[float], limit: int) -> Iterable[int]:
        """Positions that hold the first `limit` rows: nearer than the last of them by less than
        rounding can account for, so none is missed and an equal score is still seen as equal."""
        everything = range(len(self._rows))
        if self._unit is None or limit >= len(self._rows) or len(query) != self._unit.shape[1]:
            return everything
        import numpy

        with numpy.errstate(all="ignore"):
            unit = numpy.asarray(query, dtype=numpy.float64) / _length(query)
            # einsum, not @: it calls no BLAS, whose threads do not survive a fork of the process
            scores = numpy.einsum("ij,j->i", self._unit, unit.astype(numpy.float32))
            if not numpy.isfinite(scores).all():
                return everything
            slack = 4 * (self._unit.shape[1] + 8) * numpy.finfo(numpy.float32).eps
            last = numpy.partition(scores, -limit)[-limit]
        return numpy.flatnonzero(scores >= last - slack).tolist()

    def ranked(self, query: Sequence[float], limit: int) -> list[tuple[int, float]]:
        """The first `limit` rows and their cosine; rows with one score keep the order they came in."""
        if limit <= 0 or not self._rows:
            return []
        length = _length(query)
        lengths = self._lengths
        scored = [
            (
                self._rows[i],
                sum(map(mul, query, self._vectors[i]))
                / (length * (lengths[i] if lengths else _length(self._vectors[i]))),
            )
            for i in self._near(query, limit)
        ]
        scored.sort(key=lambda item: -item[1])
        return scored[:limit]
