import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def edited_indices(x, y, seed):
    """Alternately keep rows classified correctly by 1-NN on the other half."""
    if len(y) < 2:
        return np.arange(len(y))
    a, b = train_test_split(np.arange(len(y)), test_size=0.5, random_state=seed)
    knn = KNeighborsClassifier(n_neighbors=1, algorithm='brute')
    while True:
        size = len(a) + len(b)
        kept_a = a[knn.fit(x[b], y[b]).predict(x[a]) == y[a]]
        if not len(kept_a):
            break
        a = kept_a
        kept_b = b[knn.fit(x[a], y[a]).predict(x[b]) == y[b]]
        if not len(kept_b):
            break
        b = kept_b
        if len(a) + len(b) == size:
            break
    return np.sort(np.concatenate([a, b]))


def condensed_indices(x, y, seed):
    """Keep adding misclassified rows until a full scan adds no prototypes."""
    if not len(y):
        return np.empty(0, dtype=int)
    order = np.random.default_rng(seed).permutation(len(y))
    storage = np.empty(len(y), dtype=int)
    storage[0] = order[0]
    retained = np.zeros(len(y), dtype=bool)
    retained[order[0]] = True
    size = 1
    while True:
        previous_size = size
        for i in order[~retained[order]]:
            prototypes = storage[:size]
            delta = x[prototypes] - x[i]
            nearest = prototypes[np.einsum('ij,ij->i', delta, delta).argmin()]
            if y[nearest] != y[i]:
                storage[size] = i
                retained[i] = True
                size += 1
        if size == previous_size:
            return storage[:size]
