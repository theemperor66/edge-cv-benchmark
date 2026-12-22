Second Pi session, 22 December 2026 (host script scripts/revision/pi_session.py, analysis pi_session_b_analysis.py).
Blocks: newint8 (FP32 / dynamic range / static INT8 in LiteRT 2.1.0), phase1 (FP32 baseline, 13 models), mmfp (static INT8 with BATCH_MATMUL in FP32), proto (integrated prototype), y26v (FP32 reference of YOLO26, Ultralytics 8.4.74, YOLOv8n as control).
INVALID, kept for the record: block y26 and all YOLO26 PyTorch windows of ../pi_session_2026-12-22 (Ultralytics 8.3.250 does not know the detection head of YOLO26: 0.8 instead of 4.4 detections per image). phase1smoke: short test windows.
embed_latency.json: text encoder (pi_embed_latency.py). pip_freeze_bsc-s1.txt: environment of phase1, newint8, mmfp, y26v.
