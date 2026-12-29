# SemiSL_Seg3D_OneThingOneClick

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | semi_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object LiDAR scans, 4 classes from the 3D boxes |
| Verdict | **pass** - converged, above the reference: clicks only |
| Metric | val point mIoU (4 classes) = **0.589** (reference: chance / trivial baseline = 0.4746) |
| Training loss, first 10 % → last 10 % | 0.51531 → 0.00522 |
| Compute | 0.493 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

One Thing One Click (Liu et al. 2021): one labelled point per object, label propagation over super-voxels with a learned feature affinity, three self-training rounds; class IoU [0.972, 0.475, 0.497, 0.412], reference [0.955, 0.5, 0.227, 0.217]; 8000 steps, batch 8; 74993 clicks, 0.153 % of the points; peak VRAM 5.0 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/scene4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/scene4.py --model otoc
python - <<'EOF'
import json; print(json.load(open("runs/scn4_otoc/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
