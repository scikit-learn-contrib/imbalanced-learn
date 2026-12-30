import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

torch = pytest.importorskip("torch")
from imblearn.pytorch import BalancedSampler  # noqa: E402


@pytest.fixture
def data():
    return np.arange(60).reshape(30, 2), np.repeat([0, 1, 2], [6, 8, 16])


@pytest.mark.parametrize(
    "sampler, count", [(None, 6), (RandomUnderSampler(), 6), (RandomOverSampler(), 16)]
)
def test_balanced_sampler(data, sampler, count):
    X, y = data
    balanced = BalancedSampler(X, y, sampler=sampler, random_state=42)
    assert isinstance(balanced, torch.utils.data.Sampler)
    assert len(balanced) == 3 * count
    if sampler is not None:
        assert not hasattr(sampler, "sample_indices_")
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(dataset, batch_size=5, sampler=balanced)
    assert len(loader) == (3 * count + 4) // 5
    for _ in range(2):
        features, labels = zip(*loader)
        labels = torch.cat(labels).numpy()
        indices = torch.cat(features).numpy()[:, 0] // 2
        assert_array_equal(y[indices], labels)
        assert_array_equal(np.bincount(labels), [count] * 3)
        assert_array_equal(np.sort(indices), np.sort(balanced.sampler_.sample_indices_))


def test_balanced_sampler_reproducibility(data):
    X, y = data
    a = BalancedSampler(csr_matrix(X), y, random_state=0)
    b = BalancedSampler(X, y, random_state=0)
    first, second = list(a), list(a)
    assert first != second
    assert first == list(b)
    assert second == list(b)
    assert sorted(first) == sorted(second)


@pytest.mark.parametrize(
    "sampler", [SMOTE(k_neighbors=2), RandomOverSampler(shrinkage=0.2)]
)
def test_balanced_sampler_rejects_synthetic_data(data, sampler):
    with pytest.raises(ValueError, match="original samples"):
        BalancedSampler(*data, sampler=sampler)


def test_balanced_sampler_preserves_explicit_seed(data):
    X, y = data
    sampler = RandomUnderSampler(random_state=5)
    a = BalancedSampler(X, y, sampler=sampler, random_state=10)
    b = BalancedSampler(X, y, sampler=sampler, random_state=11)
    assert_array_equal(a.sampler_.sample_indices_, b.sampler_.sample_indices_)
    assert list(a) != list(b)
