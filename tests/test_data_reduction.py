import gzip
import hashlib

import numpy as np
from threadpoolctl import threadpool_limits

from waveform.data import DATA, load_waveform, split_indices
from waveform.reduction import condensed_indices, edited_indices
from waveform.study import class_counts, knn_pipeline, paired_interval


def test_canonical_data_keeps_the_first_wave():
    with gzip.open(DATA, 'rb') as dataset:
        assert hashlib.sha256(dataset.read()).hexdigest() == (
            'da332f3121943f586826f5d1b2cdd354548c59f71ddbf28c4d0c2eb623d7bfc3')
    x, y = load_waveform()
    assert x.shape == (5000, 21)
    np.testing.assert_array_equal(x[0, :3], [-1.23, -1.56, -1.75])
    assert y[0] == 2
    assert class_counts(y) == [1657, 1647, 1696]


def test_stratified_holdout_is_disjoint():
    _, y = load_waveform()
    train, test = split_indices(y, 42)
    assert (len(train), len(test)) == (4000, 1000)
    assert not np.intersect1d(train, test).size
    assert class_counts(y[test]) == [332, 329, 339]
    np.testing.assert_array_equal(test, split_indices(y, 42)[1])


def test_editing_and_condensation_keep_training_rows_only():
    x, y = load_waveform()
    train, test = split_indices(y, 42)
    with threadpool_limits(limits=1):
        edited = edited_indices(x[train], y[train], 42)
    condensed = edited[condensed_indices(x[train][edited], y[train][edited], 42)]
    assert 0 < len(condensed) < len(edited) < len(train)
    assert len(set(condensed)) == len(condensed)
    assert not np.intersect1d(train[condensed], test).size


def test_editing_preserves_both_halves_if_every_prediction_is_wrong():
    x = np.array([[0.0], [1.0]])
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(edited_indices(x, np.array([0, 1]), 42), [0, 1])


def test_condensed_prototypes_classify_the_editing_input():
    x = np.array([[0.0], [0.1], [0.2], [4.0], [4.1], [4.2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    kept = condensed_indices(x, y, 42)
    nearest = np.abs(x - x[kept].T).argmin(axis=1)
    np.testing.assert_array_equal(y[kept][nearest], y)
    assert len(kept) == 2


def test_smote_balances_the_thinned_training_rows():
    x, y = load_waveform()
    train, test = split_indices(y, 42)
    model = knn_pipeline(42, scaled=True, imbalanced=True, smote=True)
    with threadpool_limits(limits=1):
        model.fit(x[train], y[train])
        retained = model.named_steps['thin'].sample_indices_.copy()
        assert class_counts(y[train][retained]) == [1325, 659, 339]
        assert dict(model.named_steps['smote'].sampling_strategy_) == {1: 666, 2: 986}
        assert len(model.predict(x[test])) == len(test)
    np.testing.assert_array_equal(model.named_steps['thin'].sample_indices_, retained)


def test_paired_intervals_use_the_same_resampled_rows_for_both_models():
    y = np.array([0, 1, 2])
    draws = np.array([[0, 1, 2], [1, 2, 1], [0, 2, 0]])
    for metric in ('accuracy', 'macro_f1'):
        assert paired_interval(y, y, y, draws, metric) == [0.0, 0.0]
