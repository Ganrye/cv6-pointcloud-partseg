"""Object-level routing using only inputs and the frozen preliminary prediction."""
import numpy as np

LARGE = {"Airplane", "Car", "Chair", "Motorbike", "Rocket", "Table"}
SCHEMES = ("shared", "typical_size", "spread", "part_count", "minority", "category")


def spread(x):
    # Mean squared distance to centroid relative to normalization, not physical scale.
    return x.var(axis=1).sum(axis=1)


def routes(meta, category, x, first, threshold):
    n = len(x)
    cat = np.asarray(category).reshape(-1)
    labels = np.array([c in LARGE for c in meta["categories"]])
    legal = np.array([len(v) for v in meta["parts"]])
    counts = np.bincount((np.arange(n)[:, None] * 50 + first).ravel(),
                         minlength=n*50).reshape(n, 50)
    return dict(shared=np.zeros(n, dtype=int),
                typical_size=labels[cat].astype(int),
                spread=(spread(x) > threshold).astype(int),
                part_count=(legal[cat] >= 3).astype(int),
                minority=((counts > 0) & (counts <= 102)).any(axis=1).astype(int),
                category=cat.astype(int))
