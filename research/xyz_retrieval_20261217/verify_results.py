"""Read-only checks of references, hard labels, cached votes and metric denominators."""
from prepare import check, read, CACHE, HERE, OUT, BASE, DATA, data
import numpy as np
import csv


def main():
    assert check()==read(CACHE/"done.json")==read(HERE/"lock.json")["hashes"]
    tc = data("train","c")
    rng = np.random.default_rng(42)
    protocol = read(BASE/"protocol.json")
    for split in ["val","test"]:
        meta = read(DATA/split/"objects.json")
        c = data(split,"c")
        legal = np.array([len(p) for p in meta["parts"]])[c]
        offset = np.array([p[0] for p in meta["parts"]])[c]
        with np.load(CACHE/(split+".npz")) as z:
            pools = [np.flatnonzero(tc==j) for j in range(16)]
            for key in ("random_ids","near_ids"):
                ids = z[key]
                assert ids.shape==(len(c),5) and np.all(tc[ids]==c[:,None])
                assert (np.diff(np.sort(ids),axis=1)>0).all()
            assert np.array_equal(z["random_ids"],np.stack([rng.choice(pools[j],5,replace=False) for j in c]))
            for key in ("base","vote","random"):
                p = z[key]
                assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(-1),1,atol=1e-5)
                for k in range(6):
                    assert not np.any(p[legal<=k,:,k])
            assert np.all((0<=z["pair"])&(z["pair"]<2048))
            assert np.all((0<=z["alpha"])&(z["alpha"]<=.5))
            if split=="test":
                expected = np.load(OUT/"paired_predictions.npz")["new"]
                assert np.array_equal(expected,z["base"].argmax(-1)+offset[:,None])
            else:
                for name in ("tune","review"):
                    assert [meta["objects"][j][0] for j in protocol[name]]==protocol[name+"_ids"]
        print(split,len(c),"verified")
    for folder in ("paired","grouped_paired","dynamic_paired"):
        summary = read(HERE/folder/"summary.json")
        with (HERE/folder/"objects.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["id"] for r in rows]==[r[0] for r in meta["objects"]]
        assert sum(int(r["small_n"]) for r in rows)==681
        assert sum(int(r["fixed"])-int(r["harmed"]) for r in rows)==summary["net"]
        assert abs(100*np.mean([float(r["new_iou"]) for r in rows])-summary["instance_new"])<1e-9
    print("paired results verified")


if __name__=="__main__":
    main()
