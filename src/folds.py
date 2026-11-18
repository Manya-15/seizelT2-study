"""Fixed patient-grouped folds over the official training split (sub-001..096).

Every experiment imports FOLD from here so that all models see the same split.
The test split (sub-097..125) is deliberately absent: asking for it raises KeyError.
"""
import numpy as np

SEED = 20261118
N_FOLDS = 5
TRAIN_SUBS = [f"sub-{i:03d}" for i in range(1, 97)]

_rng = np.random.default_rng(SEED)
_perm = _rng.permutation(len(TRAIN_SUBS))
FOLD = {TRAIN_SUBS[j]: int(i % N_FOLDS) for i, j in enumerate(_perm)}


def fold_of(sub: str) -> int:
    return FOLD[sub]


if __name__ == "__main__":
    for k in range(N_FOLDS):
        print(k, [s for s in TRAIN_SUBS if FOLD[s] == k])
