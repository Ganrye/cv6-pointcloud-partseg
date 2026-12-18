"""Check how the original training environment and the project venv agree."""
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from paired import OLD, DEST, N
from verify import predict, load_networks
from compare import load_gate
from experiment import DATA, HERE, OUT, read, setup, sha


@torch.no_grad()
def main():
    setup()
    plan = read(HERE/"lock.json")["choices"]["single"]
    assert sha(OUT/"context_labels_493.pt") == plan["weights"]["493"]
    model,_ = load_networks(False)
    gate = load_gate("context_labels",493,189)
    x,c,y = [np.load(DATA/"test"/(s+".npy")) for s in ("x","c","y")]
    names = read(DATA/"test/objects.json")["objects"]
    archive = OLD / "all_predictions"
    with (archive/"manifest.csv").open(encoding="utf8") as f:
        paths = {r["object_id"]:r["file"] for r in csv.DictReader(f)}
    with np.load(OUT/"paired_predictions.npz") as cache:
        old,new = cache["original"],cache["new"]
    reference = np.empty_like(old)
    exceptions = []
    for i,(oid,_) in enumerate(names):
        with np.load(archive / paths[oid]) as saved:
            reference[i] = saved["prediction"]
        for j in np.flatnonzero(reference[i]!=old[i]):
            exceptions.append(dict(id=oid,slot=int(j),gt=int(y[i,j]),
                                   archive=int(reference[i,j]),old=int(old[i,j]),new=int(new[i,j])))
    assert len(exceptions) == read(DEST/"summary.json")["audit"]["archived_mismatches"]
    outputs = []
    for k in range(0,N,8):
        sl=slice(k,k+8)
        xyz=torch.from_numpy(x[sl]).cuda()
        cat=torch.from_numpy(c[sl]).long().cuda()
        a=model(xyz.transpose(1,2),F.one_hot(cat,16).float())[0].argmax(-1)
        b=predict(model,None,gate,plan["kind"],plan["cut"],xyz,cat)
        outputs.append(torch.stack([a,b]).byte().cpu().numpy())
    a,b=np.concatenate(outputs,axis=1)
    r=dict(environment=torch.__version__, n=N, different_old=int((a!=old).sum()),
           different_new=int((b!=new).sum()), different_old_vs_archive=int((a!=reference).sum()),
           exceptions=exceptions)
    print(r)
    (DEST/"runtime_check.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
