"""
Balance a PyTorch training epoch
================================

Compare the class counts seen by a standard loader and two index-based
samplers. Only the training set is resampled. The validation set keeps its
original class distribution.
"""

import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from imblearn.over_sampling import RandomOverSampler
from imblearn.pytorch import BalancedSampler

X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=0)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, stratify=y, random_state=0)
train = TensorDataset(
    torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train)
)

# %%
# Under-sampling shortens the epoch. Over-sampling repeats minority examples
# without adding rows to the training dataset.
for name, sampler in [
    ("Original", None),
    ("Under-sampled", BalancedSampler(X_train, y_train, random_state=0)),
    (
        "Over-sampled",
        BalancedSampler(X_train, y_train, sampler=RandomOverSampler(), random_state=0),
    ),
]:
    loader = DataLoader(train, batch_size=32, sampler=sampler)
    labels = torch.cat([target for _, target in loader])
    print(name, torch.bincount(labels).tolist())
print("Validation", torch.bincount(torch.as_tensor(y_valid)).tolist())
