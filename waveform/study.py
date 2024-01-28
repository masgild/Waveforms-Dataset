import platform
from importlib.metadata import version

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import CLASSES, load_waveform, split_indices
from .neighbors import benchmark_search
from .reduction import condensed_indices, edited_indices


K_VALUES = list(range(1, 64))
FOLDS = 5
SEED = 42
REPEATS = 5
BOOTSTRAPS = 2000


def class_counts(y):
    return [int(np.count_nonzero(y == label)) for label in CLASSES]


def imbalance_targets(y):
    counts = class_counts(y)
    return {1: counts[1] // 2, 2: counts[2] // 4}


def knn_pipeline(seed, *, scaled=False, imbalanced=False, smote=False):
    if smote and not imbalanced:
        raise ValueError('SMOTE is only compared on the imbalanced training condition.')
    steps = []
    if imbalanced:
        steps.append(('thin', RandomUnderSampler(sampling_strategy=imbalance_targets, random_state=seed)))
    if scaled:
        steps.append(('scale', StandardScaler()))
    if smote:
        steps.append(('smote', SMOTE(sampling_strategy='not majority', random_state=seed)))
    steps.append(('knn', KNeighborsClassifier(algorithm='brute')))
    return Pipeline(steps)


def score_curve(model, x, y, folds):
    gs = GridSearchCV(model, {'knn__n_neighbors': K_VALUES}, cv=folds, refit=False,
                      scoring={'accuracy': 'accuracy', 'macro_f1': 'f1_macro'}, error_score='raise')
    gs.fit(x, y)
    return {metric: gs.cv_results_[f'mean_test_{metric}'].tolist()
            for metric in ('accuracy', 'macro_f1')}


def selected_k(curve):
    # The grid is ordered, so the first maximum also breaks ties toward smaller k.
    return K_VALUES[int(np.argmax(curve))]


def summarize(y, predictions):
    matrix = confusion_matrix(y, predictions, labels=CLASSES)
    return dict(accuracy=float(accuracy_score(y, predictions)),
                macro_f1=float(f1_score(y, predictions, average='macro')),
                recall=(matrix.diagonal() / matrix.sum(axis=1)).tolist(),
                confusion=matrix.tolist())


def paired_interval(y, baseline, alternative, draws, metric):
    def per_draw(pred):
        if metric == 'accuracy':
            return np.mean(y[draws] == pred[draws], axis=1)
        truth, predicted = y[draws], pred[draws]
        scores = []
        for label in CLASSES:
            actual, positive = truth == label, predicted == label
            scores.append(2 * (actual & positive).sum(axis=1)
                          / np.maximum(1, actual.sum(axis=1) + positive.sum(axis=1)))
        return np.mean(scores, axis=0)

    return np.quantile(per_draw(alternative) - per_draw(baseline), [0.025, 0.975]).tolist()


def _reduction(x_train, y_train, x_test, y_test, seed, draws):
    kept = edited_indices(x_train, y_train, seed)
    condensed = kept[condensed_indices(x_train[kept], y_train[kept], seed)]
    variants = {'All training rows': np.arange(len(y_train)),
                'Edited': kept, 'Edited + condensed': condensed}
    rows = {}
    for name, indices in variants.items():
        pred = KNeighborsClassifier(n_neighbors=1, algorithm='brute').fit(
            x_train[indices], y_train[indices]).predict(x_test)
        rows[name] = dict(prototypes=len(indices), **summarize(y_test, pred))
        if name == 'All training rows':
            baseline = pred
        else:
            rows[name]['delta_ci'] = paired_interval(y_test, baseline, pred, draws, 'accuracy')
    return rows


def _leakage_audit(x, y, test, seed):
    # Deliberately invalid control. Its prototypes and score are never used by the study.
    kept = edited_indices(x, y, seed)
    pred = KNeighborsClassifier(n_neighbors=1, algorithm='brute').fit(x[kept], y[kept]).predict(x[test])
    return dict(test_rows_retained=int(np.intersect1d(kept, test).size),
                invalid_accuracy=float(accuracy_score(y[test], pred)))


def _classification(x_train, y_train, x_test, y_test, seed, draws):
    models = {
        'Raw': knn_pipeline(seed),
        'Standardized': knn_pipeline(seed, scaled=True),
        'Imbalanced': knn_pipeline(seed, scaled=True, imbalanced=True),
        'Imbalanced + SMOTE': knn_pipeline(seed, scaled=True, imbalanced=True, smote=True),
    }
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    curves = {name: score_curve(model, x_train, y_train, folds) for name, model in models.items()}
    tuning, imbalance = {}, {}
    scenarios = [(tuning, 'accuracy', ['Raw', 'Standardized']),
                 (imbalance, 'macro_f1', ['Standardized', 'Imbalanced', 'Imbalanced + SMOTE'])]
    for table, metric, names in scenarios:
        for name in names:
            k = selected_k(curves[name][metric])
            model = models[name].set_params(knn__n_neighbors=k).fit(x_train, y_train)
            pred = model.predict(x_test)
            table[name] = dict(k=k, cv_score=max(curves[name][metric]), **summarize(y_test, pred))
            if name == 'Imbalanced':
                no_smote = pred
            elif name == 'Imbalanced + SMOTE':
                table[name]['delta_ci'] = paired_interval(y_test, no_smote, pred, draws, 'macro_f1')
    return curves, tuning, imbalance


@threadpool_limits.wrap(limits=1)
def run_study(seed=SEED, repeats=REPEATS):
    if repeats < 1:
        raise ValueError('The benchmark needs at least one repeat.')
    x, y = load_waveform()
    train, test = split_indices(y, seed)
    x_train, y_train, x_test, y_test = x[train], y[train], x[test], y[test]
    draws = np.random.default_rng(seed).integers(len(test), size=(BOOTSTRAPS, len(test)))

    curves, tuning, imbalance = _classification(x_train, y_train, x_test, y_test, seed, draws)
    reduction = _reduction(x_train, y_train, x_test, y_test, seed, draws)
    search = benchmark_search(x_train, x_test, repeats)
    targets = imbalance_targets(y_train)
    counts = class_counts(y_train)
    thinned = [targets.get(label, counts[label]) for label in CLASSES]
    return dict(seed=seed, folds=FOLDS, k_values=K_VALUES, benchmark_repeats=repeats,
                bootstrap_repeats=BOOTSTRAPS,
                data=dict(train=len(train), test=len(test), features=x.shape[1],
                          train_counts=counts, test_counts=class_counts(y_test),
                          imbalanced_counts=thinned, smote_counts=[max(thinned)] * len(CLASSES),
                          train_class_means=[x_train[y_train == c].mean(axis=0).tolist() for c in CLASSES]),
                environment=dict(platform=f'{platform.system()} {platform.machine()}',
                                 python=platform.python_version(),
                                 packages={name: version(name) for name in
                                           ('numpy', 'scipy', 'scikit-learn', 'imbalanced-learn')}),
                curves=curves, tuning=tuning, reduction=reduction, imbalance=imbalance,
                search=search, leakage_audit=_leakage_audit(x, y, test, seed))
