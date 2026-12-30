"""Index-based sampling for PyTorch."""

from sklearn.base import clone
from sklearn.utils import check_random_state

from imblearn.under_sampling import RandomUnderSampler

try:
    from torch.utils.data import Sampler
except ImportError:
    # Allow documentation and test collection without PyTorch.
    Sampler = object


class BalancedSampler(Sampler):
    """Sample dataset indices for a PyTorch data loader.

    The sampler selects rows once at construction and shuffles the selected
    indices on each iteration. The sampling strategy applies to the whole
    epoch. Individual mini-batches can have different class proportions.

    .. versionadded:: 0.15

    Parameters
    ----------
    X : array-like, sparse matrix of shape (n_samples, n_features)
        Features in the same order as the PyTorch dataset.

    y : array-like of shape (n_samples,)
        Class labels in dataset order.

    sampler : sampler object, default=None
        An index-based sampler exposing ``sample_indices_`` after resampling.
        A clone of the sampler is fitted. By default, use
        :class:`~imblearn.under_sampling.RandomUnderSampler`.

    random_state : int, RandomState instance or None, default=None
        Controls shuffling and the sampler's random state if it is unset.
        Pass an integer for reproducible sequences across instances.

    Attributes
    ----------
    sampler_ : sampler object
        The fitted sampler.

    Examples
    --------
    .. code-block:: python

        from torch.utils.data import DataLoader
        from imblearn.pytorch import BalancedSampler

        X = [[1], [2], [3], [4]]
        y = [0, 0, 0, 1]
        sampler = BalancedSampler(X, y, random_state=0)
        loader = DataLoader(list(zip(X, y)), batch_size=2, sampler=sampler)
    """

    def __init__(self, X, y, *, sampler=None, random_state=None):
        if Sampler is object:
            raise ImportError("BalancedSampler requires PyTorch.")
        self._rng = check_random_state(random_state)
        self.sampler_ = RandomUnderSampler() if sampler is None else clone(sampler)
        params = self.sampler_.get_params(deep=False)
        if "random_state" in params and params["random_state"] is None:
            self.sampler_.set_params(random_state=self._rng)
        self.sampler_.fit_resample(X, y)
        if (
            not hasattr(self.sampler_, "sample_indices_")
            or getattr(self.sampler_, "shrinkage_", None) is not None
        ):
            raise ValueError(
                "The sampler must select original samples using sample_indices_. "
                "Synthetic samples cannot be represented by dataset indices."
            )

    def __iter__(self):
        return iter(self._rng.permutation(self.sampler_.sample_indices_).tolist())

    def __len__(self):
        return len(self.sampler_.sample_indices_)
