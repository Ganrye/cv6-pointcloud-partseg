"""Summarize fixed results by object category, without any fitting or selection."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    groups=defaultdict(list)
    with (HERE/'evaluation_per_object.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):groups[r['split'],r['variant'],r['policy'],r['category']].append(r)
    rows=[]
    for (split,variant,policy,category),rs in sorted(groups.items()):
        base=groups[split,'XYZ','keep',category]
        initial=float(np.mean([float(r['instance_iou']) for r in base]));final=float(np.mean([float(r['instance_iou']) for r in rs]))
        rows.append(dict(split=split,variant=variant,policy=policy,category=category,objects=len(rs),
            first_instance_miou=initial,instance_miou=final,delta_pp=100*(final-initial),
            wrong_to_right=sum(int(r['wrong_to_right']) for r in rs),right_to_wrong=sum(int(r['right_to_wrong']) for r in rs)))
    with (HERE/'evaluation_category.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps([r for r in rows if r['split']=='audit' and r['variant']=='C_final' and r['policy']=='confidence' and r['delta_pp']<-1]),flush=True)


if __name__=='__main__':main()
