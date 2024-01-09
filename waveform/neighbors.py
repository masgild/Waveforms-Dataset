from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def _squared_distances(points, point):
    delta = points - point
    return np.einsum('ij,ij->i', delta, delta)


class BruteForce:
    def __init__(self, x):
        self.x = x

    def query(self, point):
        squared = _squared_distances(self.x, point)
        index = int(squared.argmin())
        return np.sqrt(squared[index]), index


class PivotScan:
    def __init__(self, x):
        self.x = x
        self.radii = np.sqrt(_squared_distances(x, np.zeros(x.shape[1])))

    def query(self, point):
        radius = np.sqrt(point @ point)
        bounds = np.abs(self.radii - radius)
        first = bounds.argmin()
        best = np.sqrt(_squared_distances(self.x[first:first + 1], point)[0])
        # Allow roundoff in the two radii used by the reverse triangle bound.
        slack = 32 * np.finfo(float).eps * (self.radii + radius + best)
        candidates = np.flatnonzero(bounds <= best + slack)
        squared = _squared_distances(self.x[candidates], point)
        index = squared.argmin()
        return np.sqrt(squared[index]), int(candidates[index])


@dataclass(slots=True)
class _Branch:
    axis: int
    cut: float
    left: _Branch | np.ndarray
    right: _Branch | np.ndarray


class KDTree:
    def __init__(self, x, leaf_size=16):
        if not len(x) or leaf_size < 1:
            raise ValueError('A KD-tree needs points and a positive leaf size.')
        self.x = x
        self.leaf_size = leaf_size
        self.root = self._build(np.arange(len(x)), 0)

    def _build(self, indices, depth):
        if len(indices) <= self.leaf_size:
            return np.sort(indices)
        axis = depth % self.x.shape[1]
        order = indices[np.argsort(self.x[indices, axis], kind='stable')]
        middle = len(order) // 2
        return _Branch(axis, self.x[order[middle], axis],
                       self._build(order[:middle], depth + 1),
                       self._build(order[middle:], depth + 1))

    def query(self, point):
        best, index = np.inf, len(self.x)

        def visit(node):
            nonlocal best, index
            if isinstance(node, np.ndarray):
                squared = _squared_distances(self.x[node], point)
                j = squared.argmin()
                if squared[j] < best or (squared[j] == best and node[j] < index):
                    best, index = squared[j], node[j]
                return
            offset = point[node.axis] - node.cut
            near, far = (node.left, node.right) if offset < 0 else (node.right, node.left)
            visit(near)
            if offset * offset <= best:
                visit(far)

        visit(self.root)
        return np.sqrt(best), int(index)


def benchmark_search(x, queries, repeats):
    """Time serial queries and reject any result that differs from a full scan."""
    methods = {
        'Brute force': BruteForce,
        'Pivot scan': PivotScan,
        'Python KD-tree': KDTree,
        'SciPy KD-tree': cKDTree,
    }
    reference = BruteForce(x)
    truth = np.array([reference.query(point)[0] for point in queries])
    samples = {name: ([], []) for name in methods}
    for _ in range(repeats):
        for name, factory in methods.items():
            start = perf_counter()
            index = factory(x)
            built = perf_counter()
            hits = [index.query(point) for point in queries]
            done = perf_counter()
            distances, indices = map(np.asarray, zip(*hits))
            returned = np.linalg.norm(x[indices] - queries, axis=1)
            if not (np.allclose(distances, truth, rtol=1e-12, atol=1e-12)
                    and np.allclose(returned, truth, rtol=1e-12, atol=1e-12)):
                raise RuntimeError(f'{name} disagreed with the brute-force distances.')
            samples[name][0].append(built - start)
            samples[name][1].append(done - built)
    return [dict(method=name, build_ms=1_000 * float(np.median(build)),
                 query_us=1_000_000 * float(np.median(search)) / len(queries),
                 matches=len(queries))
            for name, (build, search) in samples.items()]
