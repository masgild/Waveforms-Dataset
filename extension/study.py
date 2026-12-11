"""Run the paired noise and coordinate-orientation experiments."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from waveform.data import load_waveform, split_indices
from waveform.neighbors import KDTree, _squared_distances
from waveform.reduction import condensed_indices

LEVELS = (0, 1, 2, 4, 8, 12, 19)
QUERY_LEVELS = (8, 19)
SPLIT_SEED = 42
DESIGN_SEED = 2025
PATHS = 6
LEAF_SIZE = 16
TIMED_QUERIES = 200
TIMING_REPEATS = 3
BOOTSTRAPS = 2000
OUTPUT = Path('build/noise-extension/results')
TOL = 1e-10


def template_geometry():
    """Return the three ordered templates and an orthonormal signal-first basis."""
    t = np.arange(1, 22)
    templates = np.maximum(6 - np.abs(t - np.array([7, 11, 15])[:, None]), 0).astype(float)
    basis, _ = np.linalg.qr((templates[1:] - templates[0]).T, mode='complete')
    return templates, basis


def random_basis(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.where(np.diag(r) < 0, -1, 1)


class CountedTree(KDTree):
    """The original tree and traversal, with an additional distance-work counter."""

    def query_work(self, point):
        best, index, evaluations = np.inf, len(self.x), 0

        def visit(node):
            nonlocal best, index, evaluations
            if isinstance(node, np.ndarray):
                evaluations += len(node)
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
        return best, int(index), evaluations


def exact_work(train, queries, exact_squared):
    tree = CountedTree(train, leaf_size=LEAF_SIZE)
    hits = [tree.query_work(q) for q in queries]
    squared, indices, evaluations = (np.asarray(column) for column in zip(*hits))
    delta = train[indices] - queries
    returned = np.einsum('ij,ij->i', delta, delta)
    np.testing.assert_allclose(squared, exact_squared, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(returned, exact_squared, rtol=TOL, atol=TOL)
    return evaluations


def check_rotated_neighbors(rotated_train, rotated_queries, distances):
    rotated_distances = cdist(rotated_queries, rotated_train, 'sqeuclidean')
    np.testing.assert_allclose(rotated_distances, distances, rtol=TOL, atol=TOL)
    best = distances.min(axis=1)
    alternative = rotated_distances.argmin(axis=1)
    np.testing.assert_allclose(distances[np.arange(len(rotated_queries)), alternative], best,
                               rtol=TOL, atol=TOL)


def endpoint_latency(train, queries, rotated_train, rotation):
    """Uninstrumented serial queries. The rotated time includes one map per query."""
    queries = queries[:TIMED_QUERIES]
    trees = (KDTree(train, LEAF_SIZE), KDTree(rotated_train, LEAF_SIZE))

    def aligned():
        return [trees[0].query(q) for q in queries]

    def rotated():
        return [trees[1].query(q @ rotation) for q in queries]

    methods = (aligned, rotated)
    timings = [[], []]
    for query in methods:
        query()
    for repeat in range(TIMING_REPEATS):
        for i in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            start = perf_counter()
            methods[i]()
            timings[i].append(1e6 * (perf_counter() - start) / len(queries))
    return [float(np.median(repeats)) for repeats in timings]


def accuracy_interval(correct_low, correct_high):
    rng = np.random.default_rng(DESIGN_SEED + 2)
    change = correct_high.astype(float) - correct_low
    draws = rng.integers(len(change), size=(BOOTSTRAPS, len(change)))
    return np.quantile(change[draws].mean(axis=1), [.025, .975]).tolist()


def _analyse(train, test, y_train, y_test):
    distances = cdist(test, train, 'sqeuclidean')
    nearest = distances.argmin(axis=1)
    predictions = y_train[nearest]
    exact = distances[np.arange(len(test)), nearest]
    prototypes = condensed_indices(train, y_train, SPLIT_SEED)
    reduced = y_train[prototypes[distances[:, prototypes].argmin(axis=1)]]
    work = exact_work(train, test, exact)
    return distances, exact, predictions, reduced == y_test, len(prototypes), work


@threadpool_limits.wrap(limits=1)
def run_study(*, paths=PATHS, levels=LEVELS, measure_time=True, capture_queries=False, progress=None):
    levels = tuple(levels)
    if paths < 1 or tuple(sorted(set(levels))) != levels or levels[0:1] != (0,) or levels[-1:] != (19,):
        raise ValueError('Provide at least one path and ordered, distinct levels including 0 and 19.')
    x, y = load_waveform()
    train_idx, test_idx = split_indices(y, SPLIT_SEED)
    templates, basis = template_geometry()
    z = (x - templates[0]) @ basis
    y_train, y_test = y[train_idx], y[test_idx]
    query_details = None
    if capture_queries:
        query_details = dict(test_rows=(test_idx + 1).tolist(), truth=y_test.tolist(),
                             train=len(train_idx), endpoints={}, search={})
    order_rng = np.random.default_rng(DESIGN_SEED)
    rotation_rng = np.random.default_rng(DESIGN_SEED + 1)
    orders = [order_rng.permutation(19).tolist() for _ in range(paths)]
    raw_distances = cdist(x[test_idx], x[train_idx], 'sqeuclidean')
    noise = cdist(z[test_idx, 2:], z[train_idx, 2:], 'sqeuclidean')
    noise_accuracy = float(np.mean(y_train[noise.argmin(axis=1)] == y_test))
    del noise
    rows, endpoints = [], {}
    for level in levels:
        fixed = None
        for path, order in enumerate(orders):
            # Coordinate order is canonical. Only membership changes across paths.
            columns = [0, 1] + [2 + j for j in sorted(order[:level])]
            train = np.ascontiguousarray(z[np.ix_(train_idx, columns)])
            test = np.ascontiguousarray(z[np.ix_(test_idx, columns)])
            if level in (0, 19) and fixed is not None:
                distances, exact, predictions, reduced, prototypes, work = fixed
            else:
                distances, exact, predictions, reduced, prototypes, work = _analyse(train, test, y_train, y_test)
                if level in (0, 19):
                    fixed = distances, exact, predictions, reduced, prototypes, work
                    endpoints[level] = predictions == y_test
                    if query_details is not None:
                        query_details['endpoints'][str(level)] = predictions.tolist()
                if level == 19:
                    np.testing.assert_allclose(distances, raw_distances, rtol=TOL, atol=TOL)
            rotation = random_basis(rotation_rng, len(columns))
            rotated_train = train @ rotation
            rotated_test = test @ rotation
            check_rotated_neighbors(rotated_train, rotated_test, distances)
            rotated_work = exact_work(rotated_train, rotated_test, exact)
            if query_details is not None and level in QUERY_LEVELS:
                details = query_details['search'].setdefault(str(level), dict(aligned=[], rotated=[]))
                details['aligned'].append(work.tolist())
                details['rotated'].append(rotated_work.tolist())
            row = dict(noise=level, path=path + 1, accuracy=float(np.mean(predictions == y_test)),
                       condensed_accuracy=float(reduced.mean()), prototypes=prototypes,
                       aligned=float(work.mean() / len(train)),
                       rotated=float(rotated_work.mean() / len(train)),
                       rotation_change=float((rotated_work - work).mean() / len(train)))
            if measure_time and path == 0 and level in (0, 19):
                row['latency_us'] = endpoint_latency(train, test, rotated_train, rotation)
            rows.append(row)
            if progress is not None:
                progress(level, path + 1, paths)
    metrics = dict(train=len(train_idx), test=len(test_idx), paths=paths, levels=levels,
                split_seed=SPLIT_SEED, design_seed=DESIGN_SEED, leaf_size=LEAF_SIZE,
                timed_queries=TIMED_QUERIES, timing_repeats=TIMING_REPEATS,
                bootstrap_repeats=BOOTSTRAPS, residual_accuracy=noise_accuracy,
                endpoint_accuracy_ci=accuracy_interval(endpoints[0], endpoints[19]),
                environment=dict(platform=f'{platform.system()} {platform.machine()}',
                                 python=platform.python_version(),
                                 packages={n: version(n) for n in ('numpy', 'scipy', 'scikit-learn')}),
                orders=orders, rows=rows)
    if query_details is not None:
        metrics['query_details'] = query_details
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--no-timing', action='store_true')
    args = parser.parse_args()
    result = run_study(measure_time=not args.no_timing, capture_queries=True,
                       progress=lambda m, i, n: print(f'Noise dimensions {m:2d}, path {i}/{n}', flush=True))
    args.output.mkdir(parents=True, exist_ok=True)
    details = result.pop('query_details')
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (args.output / 'queries.json').write_text(json.dumps(details, separators=(',', ':')) + '\n',
                                              encoding='utf-8')
    print(f'Results written to {args.output / "metrics.json"}')


if __name__ == '__main__':
    main()
