"""Synchronized prediction times, excluding disk I/O and transfer to CUDA."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from experiment import DATA, HERE, SEEDS, read, setup
from compare import load_gate, save
from verify import load_networks, predict


@torch.no_grad()
def main():
    setup()
    model, ssg = load_networks()
    ids = np.random.default_rng(42).choice(1867, 96, replace=False)
    x = torch.as_tensor(np.load(DATA / "val/x.npy")[ids], device="cuda")
    c = torch.as_tensor(np.load(DATA / "val/c.npy")[ids], device="cuda", dtype=torch.long)
    plan = read(HERE / "lock.json")
    def build(p, width):
        gate = load_gate(p["kind"], SEEDS[0], width)
        return lambda a, b: predict(model, ssg, gate, p["kind"], p["cut"], a, b)
    methods = dict(original=lambda a, b: model(a.transpose(1, 2), F.one_hot(b, 16).float())[0].argmax(-1),
                   single=build(plan["choices"]["single"], 189),
                   dual=build(plan["choices"]["dual"], 195))
    records = {k: [] for k in methods}
    for j in range(4):
        for k in np.roll(list(methods), j):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for a, b in zip(x.split(8), c.split(8)):
                methods[k](a, b)
            torch.cuda.synchronize()
            if j:
                records[k].append((time.perf_counter() - start) * 1000 / len(x))
    info = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, batch=8, n=len(x),
                ms_per_object=records, median={k:float(np.median(v)) for k,v in records.items()})
    print(info)
    save("timing.json", info)


if __name__ == "__main__":
    main()
