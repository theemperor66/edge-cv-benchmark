# Hardware setup

## Raspberry Pi 5 (primary target)

- Raspberry Pi 5, 8 GB, Renkforce case fan, Raspberry Pi power supply, 5 A (same in all sessions).
- Inference uses LiteRT (`ai-edge-litert`); full TensorFlow is not installed on the device.
- The control host orchestrates experiments over SSH; the Pi runs `pi_worker.py`
  and reports timing back. Keeping orchestration off the device avoids perturbing
  the measured workload.

### Power and energy

Energy is measured externally with a JT-TC66C USB power meter on the Pi's supply
rail, read over USB serial (`edgebench.power.tc66c_serial`) or Bluetooth LE
(`edgebench.power.tc66c_bluetooth`). The meter has its own supply so that the
measurement path is decoupled from the device under test. Incremental compute
energy is the active power integrated over the measurement window minus the idle
baseline, divided by the number of inferences (`edgebench.power.energy_calculator`).

### CPU frequency

Throughput and energy are sensitive to the CPU governor. The experiment in
`experiments/governor/` holds the control run with frequency logs that was used to
test (and did not confirm) DVFS as the cause of an unexpected Stage-3 result. For comparable Stage-2 numbers the
governor is pinned to `performance` at 2.4 GHz.

## NVIDIA Jetson Orin Nano (cross-device excursus)

- Jetson Orin Nano 8 GB, JetPack 6.2.1 (L4T R36.4.7), CUDA 12.6, TensorRT 10.3.
- Performance mode `MAXN_SUPER` (`nvpmodel -m 2`) with `jetson_clocks`.
- Power is read from the on-board INA3221 rails via `tegrastats` (`VDD_IN` for the
  total module); incremental compute power is `P_active - P_idle`.
- `torch`/`torchvision` must be the pinned cu126 aarch64 wheels from the
  jetson-ai-lab index; the default PyPI wheels do not match the device CUDA and
  report CUDA as unavailable. See `requirements/orin.txt`.

## Control host

A Mac or Linux x86 machine running the orchestration, the accuracy evaluation,
the INT8 export toolchains, and the plotting and validity analyses.
