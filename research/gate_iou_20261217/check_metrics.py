"""Cross-check the sparse metric computation against direct dense labels on val."""
import numpy as np
from experiment import BASE, DATA, Evaluation, Split, read


def check():
    split = Split("val")
    y = np.load(DATA / "val/y.npy")
    truth = y[split.objects, split.point]
    np.testing.assert_array_equal(split.targets, np.where(truth == split.a, 0, np.where(truth == split.b, 1, 2)))
    ids = np.array(read(BASE / "protocol.json")["tune"])
    ev = Evaluation(split, ids)
    rng = np.random.default_rng(924)
    for rate in [0., .3, 1.]:
        mask = rng.random(len(split.objects)) < rate
        sparse, scores = ev.result(mask[ev.mask])
        pred = split.first.copy()
        pred[split.objects[mask], split.point[mask]] = split.b[mask]
        dense, small = [], []
        for j in ids:
            obj = []
            for part in split.meta["parts"][split.cat[j]]:
                gt = y[j] == part
                found = pred[j] == part
                union = (gt | found).sum()
                value = (gt & found).sum() / union if union else 1.
                obj.append(value)
                if 0 < gt.sum() <= 102:
                    small.append(value)
            dense.append(np.mean(obj) * 100)
        dense = np.asarray(dense)
        np.testing.assert_allclose(scores, dense, atol=1e-10, rtol=0)
        category = np.mean([dense[ev.c == i].mean() for i in range(16)])
        np.testing.assert_allclose([sparse["instance"], sparse["category"], sparse["small"]],
                                   [dense.mean(), category, np.mean(small)*100], atol=1e-10, rtol=0)
    print("PASS: 3 masks x 930 objects, instance, category, small and each shape IoU")


if __name__ == "__main__":
    check()
