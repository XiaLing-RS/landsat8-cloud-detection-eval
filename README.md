# Cloud-mask error downstream cost — commission-dominant FP/FN decomposition

Code and experimental data for:

> Ling Xia, Xin Xia. "Commission-dominant downstream cost of cloud-mask errors in
> Sentinel-2 land-cover classification: a controlled FP/FN decomposition."
> IEEE Transactions on Geoscience and Remote Sensing (TGRS), submitted October 2026
> (under review).

## What this is
Shifts the question from "can we reduce false positives" to **"should we prioritize
reducing them"** — quantifying the real downstream cost of the two cloud-masking
error types via controlled error injection into a fixed Sentinel-2 land-cover task.

**Key finding:** commission (FP) downstream cost far exceeds omission (FN). At 15%
injection, commission drops cloud-sensitive-class mIoU by **34.0 pp** vs **10.8 pp**
for omission (paired difference +23 pp, ≈ 3.1×), concentrated on bright surfaces
(Snow/Ice, Water, Built, Bare). Dataset: Sentinel-2 / CloudSEN12+.

## Status
Manuscript under review at IEEE TGRS (submitted October 2026).
**Code and experimental data will be released here upon acceptance.**

## Citation
To be added upon acceptance.
