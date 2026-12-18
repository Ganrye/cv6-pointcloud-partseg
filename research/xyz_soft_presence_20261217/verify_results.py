"""Independent confusion-matrix replay and true-overlap diagnostic."""
import csv
from common import HERE,BASE,read,identity,save_csv,save_json
from build import DATA,data
from audit_results import compute
import numpy as np


def verify(stage):
    split = "test" if stage=="test" else "val"
    ix = np.arange(2874) if split=="test" else read(BASE/"protocol.json")["review"]
    c = data(split,"c")[ix].astype(int)
    meta = read(DATA/split/"objects.json")
    offset = np.array([p[0] for p in meta["parts"]])[c,None]
    y = data(split,"y")[ix]-offset
    k = np.array([len(p) for p in meta["parts"]])[c]
    legal = np.arange(6)<k[:,None]
    with (HERE/(stage+".csv")).open(encoding="utf-8-sig") as f:
        stats = {r["method"]:r for r in csv.DictReader(f)}
    diagnostics,details = [],[]
    with np.load(HERE/"cache"/(stage+".npz")) as z:
        assert set(stats)==set(z.files)
        for name in z.files:
            pred = z[name]
            iou,gt,found,correct = compute(y,pred,legal)
            obj = iou.sum(1)/k
            small = (gt>0)&(gt<=102)
            scores = dict(instance=100*obj.mean(),
                          category=100*np.mean([obj[c==j].mean() for j in range(16)]),
                          accuracy=100*correct.sum()/y.size,small=100*iou[small].mean(),
                          missed=((found==0)&small).sum(),absent_fp=((gt==0)&(found>0)).sum())
            for key,value in scores.items():
                assert abs(float(stats[name][key])-value)<1e-8,(name,key)
            diagnostics.append(dict(method=name,small_n=small.sum(),zero_predicted=scores["missed"],
                                    zero_intersection=((iou==0)&small).sum(),
                                    gt_present_iou=100*iou[gt>0].mean()))
            if stage=="test":
                assert small.sum()==681
                for i,j in zip(*np.nonzero(small)):
                    original = int(ix[i])
                    details.append(dict(method=name,id=meta["objects"][original][0],category=meta["categories"][c[i]],
                                        part=j+offset[i,0],gt=gt[i,j],pred=found[i,j],iou=iou[i,j]))
    save_csv(stage+"_overlap.csv",diagnostics)
    if details:
        save_csv("small_parts.csv",details)
    print(stage,len(stats),len(c),"OK")


if __name__=="__main__":
    verify("review")
    verify("test")
    hashes = identity()
    assert hashes==read(HERE/"comparison.json")["hashes"]
    save_json(HERE/"verified.json",dict(weights_and_files=hashes,unchanged=True,methods=16))
