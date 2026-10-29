# P3 evaluation analysis

All scores are 0–1. Rows describe this checkpoint, not repeated-training significance.

| Category | Objects | Mean IoU | Median IoU | P10 IoU |
|---|---:|---:|---:|---:|
| Airplane | 341 | 0.8115 | 0.8630 | 0.6273 |
| Bag | 14 | 0.6861 | 0.6824 | 0.4918 |
| Cap | 11 | 0.7827 | 0.8971 | 0.4805 |
| Car | 158 | 0.7119 | 0.7561 | 0.5111 |
| Chair | 704 | 0.8882 | 0.9309 | 0.7135 |
| Earphone | 14 | 0.6977 | 0.6066 | 0.4735 |
| Guitar | 159 | 0.9013 | 0.9132 | 0.8374 |
| Knife | 80 | 0.8375 | 0.8730 | 0.6843 |
| Lamp | 286 | 0.7758 | 0.8250 | 0.5257 |
| Laptop | 83 | 0.9489 | 0.9673 | 0.8999 |
| Motorbike | 51 | 0.6025 | 0.6274 | 0.4722 |
| Mug | 38 | 0.9278 | 0.9404 | 0.8744 |
| Pistol | 44 | 0.7987 | 0.7971 | 0.6820 |
| Rocket | 12 | 0.4895 | 0.4896 | 0.3881 |
| Skateboard | 31 | 0.7319 | 0.6621 | 0.4934 |
| Table | 848 | 0.8216 | 0.9415 | 0.5554 |

Instance mIoU: 0.828026; Class mIoU: 0.775832.

Worst = minimum shape IoU per category. Median sample = lower middle object after sorting by IoU, then object ID.
These samples are selected after evaluation for diagnosis; they are not unbiased display samples.
Per-part pooled IoU sums intersections/unions across objects; it is diagnostic and is not official shape-averaged mIoU. Unobserved pooled parts are blank.
A low score or confusion count alone does not establish the geometric cause of an error.
