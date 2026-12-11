# Upstream baseline

Source: https://github.com/yanx27/Pointnet_Pointnet2_pytorch
Commit: eb64fe0b4c24055559cea26299cb485dcb43d8dd

This repository imports the original part-segmentation entry points,
models, data utilities, data_utils/provider.py, LICENSE, and upstream README.
Local changes to the imported source:
- ShapeNetPart splits are made disjoint with test > val > train priority, without rewriting the source JSON files.
- Training uses train for optimization and val Instance mIoU for checkpoint selection; test is only evaluated by the separate test entry point.
- Validation/test point sampling is fixed per object ID and evaluation seed; evaluation model RNG is isolated from training.
- Checkpoints and logs record split fingerprints, selection split, and evaluation sampling settings. Legacy test-selected weights are rejected for training under the new protocol.

- Structured per-run CSV/JSON records, environment/source snapshots, learning curves, category IoU plots and real prediction reports are added.
- Evaluation metrics use the provided object category, with shared train/evaluation routines in partseg/partseg_engine.py.

The upstream log directory, pretrained weights, local datasets,
and Python environments are excluded from this import.
The original server training project is kept separately.
