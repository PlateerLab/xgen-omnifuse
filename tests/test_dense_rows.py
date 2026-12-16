"""The dense ranking is the plain one, score for score, however it is worked out."""

import math
import pickle
import random
import subprocess
import sys

import pytest

from omnifuse import Chunk
from omnifuse._dense import DenseRows
from omnifuse.backends.memory import InMemoryVector, MutableInMemoryVector


def _plain(rows, query, limit):
    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    scored = [(i, cosine(query, v)) for i, v in rows if v]
    scored.sort(key=lambda item: -item[1])
    return scored[:limit]


@pytest.fixture(params=["numpy", "plain"])
def how(request, monkeypatch):
    if request.param == "numpy":
        pytest.importorskip("numpy")
    else:
        monkeypatch.setitem(sys.modules, "numpy", None)  # as where it is not installed
    return request.param


def _rows(n, dim, seed=7):
    rng = random.Random(seed)
    rows = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    for i in range(0, n, 5):  # the same passage more than once: equal scores keep their order
        rows[i] = list(rows[i // 2])
    rows[3] = [0.0] * dim
    rows[4] = [x * 1e-6 for x in rows[1]]  # one direction, another length
    return list(enumerate(rows))


@pytest.mark.parametrize("limit", [0, 1, 5, 40, 299, 300, 1000])
def test_a_ranking_is_the_plain_one_score_for_score(how, limit):
    rows, rng = _rows(300, 48), random.Random(1)
    held = DenseRows(rows)
    assert (held._unit is not None) is (how == "numpy")
    for query in ([rng.gauss(0, 1) for _ in range(48)], rows[10][1], [0.0] * 48, [1] * 48):
        assert held.ranked(query, limit) == _plain(rows, query, limit)


def test_scores_closer_than_the_narrowing_can_tell_are_still_told_apart(how):
    base = [1.0] * 64
    rows = [(i, [*base[:-1], 1.0 + i * 1e-12]) for i in range(200)]
    query = [*base[:-1], 2.0]
    assert DenseRows(rows).ranked(query, 3) == _plain(rows, query, 3)


@pytest.mark.parametrize("rows", [
    [],
    [(0, None), (2, [1.0, 0.0]), (5, [])],
    [(0, [1.0, 0.0]), (1, [1.0, 0.0, 1.0])],  # lengths that differ: compared over what both have
    [(0, [1e200, 1e200]), (1, [1.0, 0.0]), (2, [3.0, 4.0])],
])
def test_rows_that_make_no_matrix_are_ranked_all_the_same(how, rows):
    for limit in (1, 2, 9):
        assert DenseRows(rows).ranked([1.0, 0.5], limit) == _plain(rows, [1.0, 0.5], limit)


def _chunks(rows):
    return [Chunk(f"c{i}", "", entities=[], embedding=v, title="") for i, v in rows]


def test_a_store_follows_what_is_put_in_and_taken_out(how):
    rows = [(i, v) for i, v in _rows(60, 16) if any(v)]
    query = rows[7][1]
    store = MutableInMemoryVector(_chunks(rows), embedder=lambda _: query)
    first = store.search("", limit=1)[0][0].id
    store.delete_chunks([first])
    assert first not in [c.id for c, _ in store.search("", limit=5)]
    store.upsert_chunks([Chunk("new", "", entities=[], embedding=list(query), title="")])
    assert store.search("", limit=1)[0][0].id in {"new", "c7"}


def test_a_stored_index_holds_the_embeddings_once(how):
    rows = [(i, v) for i, v in _rows(60, 16) if any(v)]
    store = InMemoryVector(_chunks(rows), embedder=lambda _: rows[9][1])
    before, found = len(pickle.dumps(store)), store.search("", limit=4)
    assert len(pickle.dumps(store)) == before
    back = pickle.loads(pickle.dumps(store))
    back.attach_embedder(lambda _: rows[9][1])
    assert [(c.id, s) for c, s in back.search("", limit=4)] == [(c.id, s) for c, s in found]


def test_a_search_of_words_alone_loads_no_numpy():
    asked = (
        "import sys; from omnifuse import Chunk, build_inmemory;"
        "of = build_inmemory([], [], [Chunk('a', 'return period seven days', entities=[])]);"
        "assert of.retrieve('return period', limit=1); sys.exit('numpy' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", asked], check=False).returncode == 0
