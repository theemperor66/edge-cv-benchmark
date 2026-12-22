# Environments

The experiments span three hardware roles, each with an incompatible toolchain.
Use a separate virtual environment per role.

| Role | File | Used by |
|------|------|---------|
| Control host (Mac/Linux x86) | `base.txt` | Stage 1 accuracy, Stage 2 export, plotting, validity analyses |
| Raspberry Pi 5 (target) | `device.txt` | Stage 1/2 on-device latency & energy, Stage 3 indexing |
| Jetson Orin Nano | `orin.txt` | Cross-device benchmarks, CLIP retrieval |

INT8 export is toolchain-sensitive. Several export scripts require an isolated
environment (`onnx2tf`, OpenVINO, `nobuco`, `ai-edge-torch`); the required
environment is named in each script's module docstring. The package itself is
installed in every environment with `pip install -e .` from the repository root.
