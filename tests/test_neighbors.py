from functools import partial

import numpy as np
import pytest

from waveform import neighbors
from waveform.neighbors import BruteForce, KDTree, PivotScan, benchmark_search


@pytest.mark.parametrize('factory', [partial(KDTree, leaf_size=1), PivotScan])
def test_checks_the_other_side_of_the_split(factory):
    points = np.array([[-3.0, 0.0], [0.0, 3.0], [0.2, 0.0]])
    distance, index = factory(points).query(np.array([-0.1, 0.0]))
    assert index == 2
    assert distance == pytest.approx(0.3)


@pytest.mark.parametrize('factory', [BruteForce, partial(KDTree, leaf_size=1), PivotScan])
def test_equal_distances_prefer_the_first_row(factory):
    points = np.array([[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    assert factory(points).query(np.array([0.0, 0.0])) == (1.0, 0)
    assert factory(points).query(points[0]) == (0.0, 0)


@pytest.mark.parametrize('dimensions', [1, 2, 21])
def test_exact_search_agrees_with_a_full_scan(dimensions):
    rng = np.random.default_rng(dimensions)
    points, queries = rng.normal(size=(273, dimensions)), rng.normal(size=(23, dimensions))
    reference, tree, pivot = BruteForce(points), KDTree(points), PivotScan(points)
    for point in queries:
        assert tree.query(point) == reference.query(point)
        assert pivot.query(point) == reference.query(point)


def test_benchmark_checks_all_queries_including_the_scipy_tree():
    rng = np.random.default_rng(42)
    results = benchmark_search(rng.random((23, 4)), rng.random((7, 4)), repeats=2)
    assert len(results) == 4
    assert all(row['matches'] == 7 and row['query_us'] > 0 for row in results)


def test_benchmark_rejects_a_correct_distance_paired_with_the_wrong_row(monkeypatch):
    class WrongIndex(BruteForce):
        def query(self, point):
            distance, _ = super().query(point)
            return distance, 0

    monkeypatch.setattr(neighbors, 'KDTree', WrongIndex)
    with pytest.raises(RuntimeError, match='Python KD-tree disagreed'):
        benchmark_search(np.array([[0.0], [1.0]]), np.array([[1.1]]), repeats=1)
