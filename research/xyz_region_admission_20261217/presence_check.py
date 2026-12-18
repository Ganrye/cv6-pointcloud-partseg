"""Post-hoc diagnostics. Frozen XYZ presence score plus independent patch votes."""
import sys
import numpy as np
import torch
from admission import CACHE,OUT,PLAN,read,sha,setup,fingerprint,prepare,write,TRACKS,cpu,metrics,dump
from runpy import run_path

# The upstream retrieval pipeline also imports a module called evaluate.
evaluation = run_path(str(OUT/"evaluate.py"))
diagnostics,counts = evaluation["diagnostics"],evaluation["counts"]


def decide(rule,exists):
    prior = exists[:,None,:]
    known = rule.whole[:,None,:]
    for votes in (1,2,4):
        local = rule.support>=votes
        if votes!=4:
            yield "local"+str(votes),rule.apply(known|local)
        yield "presence"+str(votes),rule.apply(known|(local&(prior>=.5)))
    # More than one local vote is required when presence is uncertain.
    yield "graded",rule.apply(known | ((rule.support>=1)&(prior>=.75))
                              | ((rule.support>=2)&(prior>=.5)) | ((rule.support>=4)&(prior>=.25)))


@torch.no_grad()
def main(stage):
    assert stage in ("tune","review","test")
    setup()
    assert fingerprint()==read(PLAN)["hashes"]
    ev,rules = prepare(stage)
    rows,pairs,preds,parts = [],[],{},[]
    for track in TRACKS:
        rule = rules[track]
        ref = rule.baselines["whole4"]
        base = counts(ev,ref)
        choices = {"whole4":ref,"local4":rule.baselines["local4"]}
        choices.update({k:cpu(v) for k,v in decide(rule,ev.exists)})
        for name,p in choices.items():
            assert np.all(rule.inside.cpu().numpy()|(p==rule.baselines["shape"]))
            vals = counts(ev,p)
            found = vals[1]
            preds[track+"_"+name] = p
            rows.append(dict(track=track,method=name,**metrics(ev,p),
                             absent_points=int(found[ev.gt==0].sum()),
                             small_extra_points=int(((p!=ev.y)&np.take_along_axis(ev.small,p,axis=1)).sum())))
            if name not in ("whole4","local4") and stage!="tune":
                pairs.append(dict(track=track,method=name,reference="whole4",
                                  **diagnostics(ev,ref,p,base,vals)))
            if stage=="test":
                changed = (found!=base[1])|(vals[2]!=base[2])
                for i,j in zip(*np.nonzero(changed&ev.legal)):
                    oid,cat = ev.meta["objects"][i]
                    parts.append(dict(track=track,method=name,id=oid,category=cat,part=ev.off[i]+j,
                                      gt=ev.gt[i,j],before=base[1][i,j],after=found[i,j],
                                      before_iou=base[2][i,j],after_iou=vals[2][i,j]))
    write(stage+"_presence.csv",rows)
    if pairs:
        write(stage+"_presence_changes.csv",pairs)
    if parts:
        write("test_presence_parts.csv",parts)
    np.savez_compressed(CACHE/(stage+"_presence.npz"),**preds)
    dump(CACHE/(stage+"_presence.json"),dict(source=sha(OUT/"presence_check.py"),selection=sha(PLAN)))
    assert fingerprint()==read(PLAN)["hashes"]
    print(stage,"done",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
