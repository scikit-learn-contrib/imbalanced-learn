"""Test the module under sampler."""
# Authors: Guillaume Lemaitre <g.lemaitre58@gmail.com>
#          Christos Aridas
# License: MIT

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._testing import assert_allclose, assert_array_equal

from imblearn.over_sampling import ADASYN

RND_SEED = 0
X = np.array(
    [
        [0.11622591, -0.0317206],
        [0.77481731, 0.60935141],
        [1.25192108, -0.22367336],
        [0.53366841, -0.30312976],
        [1.52091956, -0.49283504],
        [-0.28162401, -2.10400981],
        [0.83680821, 1.72827342],
        [0.3084254, 0.33299982],
        [0.70472253, -0.73309052],
        [0.28893132, -0.38761769],
        [1.15514042, 0.0129463],
        [0.88407872, 0.35454207],
        [1.31301027, -0.92648734],
        [-1.11515198, -0.93689695],
        [-0.18410027, -0.45194484],
        [0.9281014, 0.53085498],
        [-0.14374509, 0.27370049],
        [-0.41635887, -0.38299653],
        [0.08711622, 0.93259929],
        [1.70580611, -0.11219234],
    ]
)
Y = np.array([0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0])
R_TOL = 1e-4


def test_ada_init():
    sampling_strategy = "auto"
    ada = ADASYN(sampling_strategy=sampling_strategy, random_state=RND_SEED)
    assert ada.random_state == RND_SEED


def test_ada_fit_resample():
    ada = ADASYN(random_state=RND_SEED)
    X_resampled, y_resampled = ada.fit_resample(X, Y)
    X_gt = np.array(
        [
            [0.11622591, -0.0317206],
            [0.77481731, 0.60935141],
            [1.25192108, -0.22367336],
            [0.53366841, -0.30312976],
            [1.52091956, -0.49283504],
            [-0.28162401, -2.10400981],
            [0.83680821, 1.72827342],
            [0.3084254, 0.33299982],
            [0.70472253, -0.73309052],
            [0.28893132, -0.38761769],
            [1.15514042, 0.0129463],
            [0.88407872, 0.35454207],
            [1.31301027, -0.92648734],
            [-1.11515198, -0.93689695],
            [-0.18410027, -0.45194484],
            [0.9281014, 0.53085498],
            [-0.14374509, 0.27370049],
            [-0.41635887, -0.38299653],
            [0.08711622, 0.93259929],
            [1.70580611, -0.11219234],
            [0.88161986, -0.2829741],
            [0.35681689, -0.18814597],
            [1.4148276, 0.05308106],
            [0.3136591, -0.31327875],
        ]
    )
    y_gt = np.array(
        [0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    )
    assert_allclose(X_resampled, X_gt, rtol=R_TOL)
    assert_array_equal(y_resampled, y_gt)


@pytest.mark.parametrize("extra", [1, 2, 3, 5, 10])
def test_ada_fit_resample_small_sampling_strategy(extra):
    """Check that a small `sampling_strategy` request is generated exactly.

    Non-regression test for:
    https://github.com/scikit-learn-contrib/imbalanced-learn/issues/1245

    When the number of samples to generate is small compared to the number
    of minority samples, rounding each share independently used to round
    every share to 0 (raising a `ValueError`) or to generate a total
    different from the requested one.
    """
    X, y = make_classification(
        n_samples=120,
        n_classes=3,
        n_informative=5,
        n_redundant=0,
        weights=[0.5, 0.3, 0.2],
        random_state=RND_SEED,
    )
    n_target = np.sum(y == 1) + extra
    ada = ADASYN(sampling_strategy={1: n_target}, random_state=RND_SEED)
    _, y_resampled = ada.fit_resample(X, y)
    assert np.sum(y_resampled == 1) == n_target


def test_ada_fit_resample_allocation_ties():
    """Check that tied shares are allocated in the original ordering.

    The four minority samples have 1, 1, 3 and 1 neighbours from the other
    class, so generating 3 samples gives shares of 0.5, 0.5, 1.5 and 0.5:
    every remainder ties and the allocation is [1, 1, 1, 0]. Computing the
    shares in floating point used to break the tie (the 1.5 share came out
    as 1.5000000000000004), allocating [1, 0, 2, 0] instead, which is
    visible in the second generated sample: it is interpolated from the
    second minority sample (73) rather than the third one (12).
    """
    X = np.array([82, 73, 12, 81, 15, 99, 60, 26, 27, 28, 13], dtype=float)
    X = X[:, None]
    y = np.repeat([1, 0], [4, 7])
    ada = ADASYN(n_neighbors=3, sampling_strategy={1: 7}, random_state=RND_SEED)
    X_resampled, y_resampled = ada.fit_resample(X, y)
    assert_array_equal(y_resampled, np.hstack([y, [1, 1, 1]]))
    assert_allclose(
        X_resampled[len(y) :, 0],
        [81.39723662, 77.90394865, 37.84294276],
        rtol=R_TOL,
    )


def test_ada_fit_resample_nn_obj():
    nn = NearestNeighbors(n_neighbors=6)
    ada = ADASYN(random_state=RND_SEED, n_neighbors=nn)
    X_resampled, y_resampled = ada.fit_resample(X, Y)
    X_gt = np.array(
        [
            [0.11622591, -0.0317206],
            [0.77481731, 0.60935141],
            [1.25192108, -0.22367336],
            [0.53366841, -0.30312976],
            [1.52091956, -0.49283504],
            [-0.28162401, -2.10400981],
            [0.83680821, 1.72827342],
            [0.3084254, 0.33299982],
            [0.70472253, -0.73309052],
            [0.28893132, -0.38761769],
            [1.15514042, 0.0129463],
            [0.88407872, 0.35454207],
            [1.31301027, -0.92648734],
            [-1.11515198, -0.93689695],
            [-0.18410027, -0.45194484],
            [0.9281014, 0.53085498],
            [-0.14374509, 0.27370049],
            [-0.41635887, -0.38299653],
            [0.08711622, 0.93259929],
            [1.70580611, -0.11219234],
            [0.88161986, -0.2829741],
            [0.35681689, -0.18814597],
            [1.4148276, 0.05308106],
            [0.3136591, -0.31327875],
        ]
    )
    y_gt = np.array(
        [0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    )
    assert_allclose(X_resampled, X_gt, rtol=R_TOL)
    assert_array_equal(y_resampled, y_gt)
