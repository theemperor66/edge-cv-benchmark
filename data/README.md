# Data

Datasets are not redistributed with this repository. The accuracy measurements
use the COCO val2017 split.

## COCO val2017

Download the validation images and annotations from <https://cocodataset.org>:

```
datasets/coco_val/
  val2017/                 # 5000 images
  annotations/instances_val2017.json
```

Set the location with the `--dataset-root` argument of the evaluation scripts
(default: `datasets/coco_val`). The Raspberry Pi worker instead reads the path
from `config/experiment_config.yaml` (`dataset.root_path`).

## Fixed 2000-image subset

To keep on-device evaluation tractable, accuracy is measured on a 2000-image
subset of val2017 rather than the full split. Two deterministic subsets are
used. Each is fixed and reproducible, but they are not the same 2000 images:

- **Point estimates** (Stage-1 baseline and Stage-2 quantized mAP) use a seeded
  random sample: `random.seed(42)` over the val2017 sample list.
- **Bootstrap confidence intervals and the conf=0.001 literature comparison**
  (`experiments/validity/`) use the first 2000 images in annotation order,
  via `COCODataset.load(max_images=2000)`.

Both selections are deterministic and identical on every machine. Because the
two subsets differ, a confidence interval quantifies the sampling uncertainty of
its own subset rather than of the point estimate; the gap between two 2000-image
draws of val2017 is small relative to the interval width. The exact protocol and
subset behind every reported number is recorded in the `protocols` block written
by `tools/consolidate_final_results.py`.

## Operating point

Unless stated otherwise, mAP@[0.5:0.95] is reported at the deployment operating
point `conf = 0.25`. The literature-comparison analysis in
`experiments/validity/` re-evaluates at `conf = 0.001` to match the convention
used by upstream repositories; the two operating points are not directly
comparable (see the thesis discussion of this offset).
