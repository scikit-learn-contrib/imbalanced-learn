"""
==================================================
Evaluate resampling with repeated groups of samples
==================================================

Suppose a classifier predicts whether a device will fail using repeated sensor
readings. If deployment means predicting on a new device, a validation split
must hold out entire devices. Putting the sampler inside a pipeline protects
the validation rows from resampling, but the splitter still decides whether
a device appears on both sides of a fold.
"""

# %%
# Generate repeated measurements around a device-specific fingerprint. Failures
# are rare, and the first sensor has a weak association with failure. Readings
# from the same device are deliberately much closer than those from two devices.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
device_labels = np.repeat([0, 1], [80, 20])
fingerprints = rng.normal(size=(len(device_labels), 5))
fingerprints[:, 0] += device_labels
device_ids = np.repeat(np.arange(len(device_labels)), 5)
X = fingerprints[device_ids] + rng.normal(scale=0.05, size=(len(device_ids), 5))
y = device_labels[device_ids]

# %%
# Fit exactly the same training pipeline in each fold. Use balanced accuracy so
# the common class does not dominate the result. Each held-out fold retains
# its original class distribution.
model = make_pipeline(RandomOverSampler(random_state=42), KNeighborsClassifier(n_neighbors=3))
row_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
group_folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = {
    "Hold out readings": row_folds.split(X, y),
    "Hold out devices": group_folds.split(X, y, groups=device_ids),
}

fig, ax = plt.subplots()
for position, (label, folds) in enumerate(splits.items()):
    scores = []
    for train, test in folds:
        model.fit(X[train], y[train])
        scores.append(balanced_accuracy_score(y[test], model.predict(X[test])))
    ax.scatter(np.full(len(scores), position), scores, label=label)
    ax.plot([position - 0.15, position + 0.15], [np.mean(scores)] * 2, color="black")
ax.set(xticks=[0, 1], xticklabels=list(splits), ylabel="Balanced accuracy", ylim=(0, 1.05))
ax.set_title("Each point is one validation fold; the line is the mean")
fig.tight_layout()
plt.show()

# %%
# With a row-level split, the nearest neighbors often include measurements
# from a device seen during training. Holding out devices tests the deployment
# question directly. The gap in this synthetic example measures how strongly
# the model relies on the device fingerprint.
