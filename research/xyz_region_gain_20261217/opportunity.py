"""Offline attribution only. Uses GT after selection and cannot update predictions."""
import numpy as np
from gain_data import CACHE,TRACKS,MODES
from gain_net import dataset,write
from assess_gain import context
from audit_results import compute


def main():
    ev = context("test")
    rows = []
    with dataset("test") as z,np.load(CACHE/"test_predictions.npz") as preds:
        for t in TRACKS:
            before = preds[t+"_whole4"]
            proposal = preds[t+"_direct"]
            old_iou,_,old_n,_ = compute(ev.y,before,ev.legal)
            for mode in MODES:
                base = preds[t+("_closed" if mode=="novel" else "_shape")]
                out = preds[t+"_"+mode]
                iou,_,n,_ = compute(ev.y,out,ev.legal)
                actual = ev.small&(old_n==0)
                possible = np.zeros_like(ev.small)
                for p in (proposal,base):
                    possible |= compute(ev.y,p,ev.legal)[0]>0
                absent = (ev.gt==0)&(old_n>0)
                # Even selecting separately at every point cannot remove an
                # absent label which both allowed choices predict at that point.
                immutable = np.zeros_like(ev.small)
                i,j = np.nonzero(base==proposal)
                immutable[i,base[i,j]] = True
                rows.append(dict(track=t,mode=mode,old_misses=int(actual.sum()),
                            missed_with_any_possible_hit=int((actual&possible).sum()),
                            recovered_with_hit=int((actual&(iou>0)).sum()),
                            recovered_wrong_only=int((actual&(n>0)&(iou==0)).sum()),
                            new_misses=int((ev.small&(old_n>0)&(n==0)).sum()),
                            old_absent_fp=int(absent.sum()),
                            old_absent_fp_immutable=int((absent&immutable).sum()),
                            absent_removed=int((absent&(n==0)).sum()),
                            absent_created=int(((ev.gt==0)&(old_n==0)&(n>0)).sum())))
    write("test_opportunity.csv",rows)


if __name__=="__main__":
    main()
