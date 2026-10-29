# P3 evaluation analysis

All scores are 0–1. Rows describe this checkpoint, not repeated-training significance.

| Category | Objects | Mean IoU | Median IoU | P10 IoU |
|---|---:|---:|---:|---:|
| Airplane | 341 | 0.8276 | 0.8688 | 0.6597 |
| Bag | 14 | 0.7746 | 0.7722 | 0.6641 |
| Cap | 11 | 0.8180 | 0.9598 | 0.4185 |
| Car | 158 | 0.7406 | 0.7807 | 0.5513 |
| Chair | 704 | 0.9003 | 0.9388 | 0.7487 |
| Earphone | 14 | 0.7179 | 0.6446 | 0.5669 |
| Guitar | 159 | 0.9075 | 0.9180 | 0.8503 |
| Knife | 80 | 0.8601 | 0.8997 | 0.7330 |
| Lamp | 286 | 0.8023 | 0.8444 | 0.5683 |
| Laptop | 83 | 0.9507 | 0.9687 | 0.9157 |
| Motorbike | 51 | 0.6012 | 0.6053 | 0.4456 |
| Mug | 38 | 0.9407 | 0.9479 | 0.9031 |
| Pistol | 44 | 0.8005 | 0.8337 | 0.6609 |
| Rocket | 12 | 0.5426 | 0.5278 | 0.4813 |
| Skateboard | 31 | 0.7437 | 0.7980 | 0.5070 |
| Table | 848 | 0.8193 | 0.9426 | 0.5622 |

Instance mIoU: 0.838679; Class mIoU: 0.796721.

Worst = minimum shape IoU per category. Median sample = lower middle object after sorting by IoU, then object ID.
These samples are selected after evaluation for diagnosis; they are not unbiased display samples.
Per-part pooled IoU sums intersections/unions across objects; it is diagnostic and is not official shape-averaged mIoU. Unobserved pooled parts are blank.
A low score or confusion count alone does not establish the geometric cause of an error.
