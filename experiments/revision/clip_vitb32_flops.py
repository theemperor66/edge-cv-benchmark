#!/usr/bin/env python3
"""Analytic compute of the CLIP ViT-B/32 image encoder at 224x224 (revision Issue 10).

Used only to phrase the *unmeasured* Pi-CPU estimate in Sec. 4.3 against Tab. 10, whose GFLOPs follow
the Ultralytics convention (GFLOPs = 2 x multiply-accumulates). Architecture constants from the CLIP
ViT-B/32 configuration: patch 32, width 768, 12 layers, MLP ratio 4, 224x224 input -> 49 patches + CLS.
Linear layers and attention matmuls only (LayerNorm/GELU/softmax are negligible). Deterministic.
"""
P, D, L, H, R = 32, 768, 12, 224, 4
n = (H // P) ** 2 + 1                     # 50 tokens
patch = (H // P) ** 2 * (P * P * 3) * D   # patch embedding MACs
per_layer = 3 * n * D * D + 2 * n * n * D + n * D * D + 2 * n * D * (R * D)
macs = patch + L * per_layer
print(f"tokens={n}  GMACs={macs/1e9:.2f}  GFLOPs(2xMAC)={2*macs/1e9:.2f}")
