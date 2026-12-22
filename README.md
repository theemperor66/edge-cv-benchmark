# Resource-efficient object detection on edge hardware

Reproduction code for a study of CNN, hybrid, and transformer object detectors
under CPU-only edge constraints, of INT8 post-training quantization, and of
local semantic search over detections. The primary target is the Raspberry Pi 5;
a cross-device excursus repeats the measurements on an NVIDIA Jetson Orin Nano.

The study is organised in three stages and one excursus:

1. **Baseline** — accuracy, latency, and energy for 13 detectors on the Raspberry Pi 5
   under a single measurement protocol with external power metering.
2. **Quantization** — INT8 post-training quantization in LiteRT, as *dynamic-range* and as
   *static* models. Latency and energy of five YOLO models are measured on the Pi, accuracy
   of eight models off-device.
3. **Indexing and search** — a local, class-based semantic retrieval layer over the
   detection stream.
4. **Cross-device excursus** — the same models on a Jetson Orin Nano, plus a per-object
   CLIP retrieval evaluation.

## Repository layout

```
edgebench/            Installable library (models, evaluation, power, indexing, analysis, utils)
experiments/
  stage1_baseline/    Baseline latency, energy, and accuracy
  stage2_quantization/INT8 export, QAT, and quantized-accuracy evaluation
  stage3_indexing/    Detection database and query benchmarks
  crossdevice_orin/   Jetson Orin Nano benchmarks and CLIP retrieval
  validity/           Bootstrap CIs, literature comparison, retrieval calibration, ANN scaling
  governor/           CPU-governor / DVFS control experiment
  revision/           Controlled measurements on the Pi 5 (baseline, INT8, prototype) and re-analyses
tools/                Result consolidation, plotting, data conversion
config/               Experiment configuration
data/                 Dataset acquisition instructions (data is not redistributed)
results/reference/    Canonical result files and raw measurement data used in the thesis
docs/                 Reproduction guide and hardware setup
```

## Installation

Install the library in editable mode in each environment (see
`requirements/README.md` for the three hardware roles):

```
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install -r requirements/base.txt        # control host
```

All scripts import the library as `edgebench` and are run from the repository root.

## Data

The accuracy measurements use a deterministic 2000-image subset of COCO val2017.
The dataset is not redistributed; see [`data/README.md`](data/README.md) for
acquisition and the subset definition.

## Reproduction

Each stage directory contains a `README.md` with the exact commands, the required
environment, and the expected output. The reference outputs in `results/reference/`
allow direct comparison.

| Result in the thesis | Directory |
|----------------------|-----------|
| Accuracy of 13 baseline models | `experiments/stage1_baseline/` |
| Latency / energy of 13 baseline models, INT8 variants, integrated prototype (controlled protocol) | `experiments/revision/`, `results/reference/stages_experiments/pi_session_2026-12-22b/` |
| INT8 quantization (dynamic range), fake-quant fine-tuning | `experiments/stage2_quantization/` |
| Indexing overhead and query latency | `experiments/stage3_indexing/` |
| Cross-device speedup and CLIP retrieval accuracy | `experiments/crossdevice_orin/` |
| Bootstrap CIs, literature comparison, ANN scaling, retrieval calibration | `experiments/validity/` |
| Governor control run with frequency logs | `experiments/governor/` |
| Dynamic-range vs. static INT8 for eight models, new conversion of YOLO12; paired mAP bootstrap, τ cross-validation, Stage-3 overhead statistics, measurement precision; Pi session of 22 December 2026 | `experiments/revision/` |

A consolidated walkthrough is given in [`docs/reproduction.md`](docs/reproduction.md);
the hardware setup is described in [`docs/hardware.md`](docs/hardware.md).

## Citation and license

See `CITATION.cff`. The code is released under the MIT License (`LICENSE`).
Third-party model weights and datasets retain their respective licenses.
