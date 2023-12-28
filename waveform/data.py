from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


DATA = Path(__file__).resolve().parents[1] / 'data' / 'waveform.data.gz'
CLASSES = (0, 1, 2)
N_FEATURES = 21


def load_waveform(path=DATA):
    rows = np.loadtxt(path, delimiter=',')
    if rows.shape != (5000, N_FEATURES + 1) or not np.isfinite(rows).all():
        raise ValueError('Expected 5,000 complete rows with 21 features and a label.')
    if set(rows[:, -1]) != set(CLASSES):
        raise ValueError('Expected class labels 0, 1, and 2.')
    return rows[:, :-1], rows[:, -1].astype(int)


def split_indices(y, seed):
    return train_test_split(np.arange(len(y)), test_size=1000, stratify=y, random_state=seed)
