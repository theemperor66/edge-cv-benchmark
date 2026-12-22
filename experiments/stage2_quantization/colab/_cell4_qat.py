# CELL 4 — QAT seed (Route B): core-torch fake-quant fine-tune, no torchao/PT2E.
"""
Cell 4 - Route B QAT seed fine-tune (parametrize-weight-only, hardened synthesis)

Inserts per-channel symmetric fake-quant (TFLite-style int8 weight scheme) into
every Conv2d weight via torch.nn.utils.parametrize, fine-tunes the raw FP32
weights through the straight-through estimator (STE) with knowledge distillation
against a frozen FP32 teacher, then strips all parametrizations so the saved
yolov8s_qat.pt is a VANILLA Ultralytics checkpoint (plain weight/bias keys, FP32)
that Cell 5's onnx2tf export loads like any normal YOLO checkpoint.

Uses ONLY core torch ops:
  torch.fake_quantize_per_channel_affine(input, scale[f32], zero_point[int32],
                                         axis, quant_min, quant_max)   # STE backward
  torch.nn.utils.parametrize.{register,remove}_parametrizations
No torchao, no PT2E/export flow, no XNNPACKQuantizer, no torch.ao FakeQuantize.

Key hardening vs. the naive design (each verified in adversarial review):
  * student.requires_grad_(True): a freshly loaded YOLO(WEIGHTS).model has ALL
    params frozen (requires_grad=False). Without this, the requires_grad-filtered
    optimizer list is EMPTY and Adam raises ValueError -> the cell would crash
    before training and the saved weights would be the ORIGINAL ones. This single
    line makes the QAT real.
  * EMA-smoothed per-channel weight scale (temporary buffer, deleted at re-bake)
    instead of an instantaneous per-forward amax, for a more stable quant grid.
  * Deterministic FP32 manual checkpoint save that preserves the original
    Ultralytics metadata (train_args/names/task) and nulls 'ema' (a non-None ema
    would shadow the fine-tuned model on reload). Avoids YOLO.save()'s
    unconditional deepcopy(model).half() FP16 down-cast.
"""
import torch, torch.nn as nn, types, glob, cv2, numpy as np
import torch.nn.utils.parametrize as P
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

WEIGHTS = 'yolov8s.pt'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------------------------------------------------------------------------
# Scaffold (re-declared per spec): raw head forward + Detect patch.
# raw_head_forward returns the 3 raw per-scale conv outputs only (ai-edge-torch #170).
# ---------------------------------------------------------------------------
def raw_head_forward(self, x):
    return [torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1) for i in range(self.nl)]

def patch(m):
    for mod in m.modules():
        if isinstance(mod, Detect):
            mod.export = True
            mod.forward = types.MethodType(raw_head_forward, mod)
    return m

student = patch(YOLO(WEIGHTS).model.to(dev).train())
teacher = patch(YOLO(WEIGHTS).model.to(dev).eval())

# CRITICAL: Ultralytics loads inference checkpoints with every param frozen.
# Unfreeze the student so its conv weights are trainable leaves; keep teacher frozen.
student.requires_grad_(True)
for p in teacher.parameters():
    p.requires_grad_(False)

# ---------------------------------------------------------------------------
# Calibration batch generator (300-image set already on disk).
# ---------------------------------------------------------------------------
def batches(bs=8):
    paths = sorted(glob.glob('/content/calib/images/*.jpg'))
    for i in range(0, len(paths) - bs, bs):
        ims = [cv2.cvtColor(cv2.resize(cv2.imread(p), (640, 640)), cv2.COLOR_BGR2RGB)
               for p in paths[i:i + bs]]
        yield torch.from_numpy(np.stack(ims).transpose(0, 3, 1, 2)).float().div(255).to(dev)

# ---------------------------------------------------------------------------
# Per-channel symmetric fake-quant parametrization (TFLite int8 weight scheme).
#   axis 0, qmin/qmax = -127/127, zero_point = 0.
#   Scale = per-out-channel (EMA-smoothed amax)/127, computed under no_grad from
#   the detached weight (scale is a statistic, not a learnable). The functional
#   op carries a true STE backward, so gradients flow straight to the raw FP32
#   .original weight; in-range grad=1, out-of-range grad=0 (no whole-tensor zero).
#   The EMA buffer is TEMPORARY: removed wholesale when the parametrization is
#   stripped at re-bake, so it never appears in the saved state_dict.
# ---------------------------------------------------------------------------
class PerChannelWeightFakeQuant(nn.Module):
    def __init__(self, num_channels, axis=0, qmin=-127, qmax=127, momentum=0.1):
        super().__init__()
        self.axis = axis
        self.qmin = qmin
        self.qmax = qmax
        self.momentum = momentum
        # zero_point fixed at 0 (symmetric); int32 is required by the functional op.
        self.register_buffer('zero_point', torch.zeros(num_channels, dtype=torch.int32))
        # EMA amax tracker (temporary; stripped at re-bake).
        self.register_buffer('amax_ema', torch.zeros(num_channels))
        self.register_buffer('inited', torch.zeros(1))

    def forward(self, w):
        red_dims = [d for d in range(w.dim()) if d != self.axis]
        with torch.no_grad():
            cur = w.detach().abs().amax(dim=red_dims).clamp_min(1e-8)
            if float(self.inited) == 0.0:
                self.amax_ema.copy_(cur)
                self.inited.fill_(1.0)
            else:
                self.amax_ema.mul_(1.0 - self.momentum).add_(self.momentum * cur)
            scale = (self.amax_ema / float(self.qmax)).to(torch.float32)
        return torch.fake_quantize_per_channel_affine(
            w, scale, self.zero_point, self.axis, self.qmin, self.qmax)

# Attach to every Conv2d weight. Track patched convs for deterministic stripping.
patched_convs = []
for module in student.modules():
    if isinstance(module, nn.Conv2d):
        if P.is_parametrized(module, 'weight'):   # guard partial re-runs
            continue
        fq = PerChannelWeightFakeQuant(module.out_channels, axis=0).to(dev)
        P.register_parametrization(module, 'weight', fq)
        patched_convs.append(module)
print(f'[QAT] inserted per-channel weight fake-quant into {len(patched_convs)} Conv2d layers')

# ---------------------------------------------------------------------------
# Optimizer MUST be built AFTER registration so it captures the live leaf tensors
# 'parametrizations.weight.original' (these receive the STE gradients).
# ---------------------------------------------------------------------------
trainable = [p for p in student.parameters() if p.requires_grad]
assert trainable, 'no trainable params - did student.requires_grad_(True) run?'
opt = torch.optim.Adam(trainable, lr=1e-5)
mse = nn.MSELoss()
print(f'[QAT] optimizing {len(trainable)} trainable tensors')

# ---------------------------------------------------------------------------
# KD fine-tune loop (~300 steps). Teacher forward under no_grad.
# KD loss = sum of MSE over the 3 raw head tensors (student vs teacher).
# ---------------------------------------------------------------------------
TARGET_STEPS = 300
LOG_EVERY = 25
student.train()
step = 0
while step < TARGET_STEPS:
    made_progress = False
    for imgs in batches(bs=8):
        made_progress = True
        with torch.no_grad():
            t_out = teacher(imgs)               # list of 3 tensors [B,64+nc,H,W]
        s_out = student(imgs)                   # list of 3 tensors, weights fake-quantized
        loss = sum(mse(s, t) for s, t in zip(s_out, t_out))

        opt.zero_grad(set_to_none=True)
        loss.backward()                         # STE pushes grads into raw FP32 weights
        opt.step()

        if step % LOG_EVERY == 0:
            print(f'[QAT] step {step:4d}/{TARGET_STEPS}  KD loss = {loss.item():.6f}')
        step += 1
        if step >= TARGET_STEPS:
            break
    if not made_progress:
        print('[QAT] WARNING: no calibration images yielded a batch; check /content/calib/images')
        break
print(f'[QAT] fine-tune complete after {step} steps')

# ---------------------------------------------------------------------------
# RE-BAKE: strip every parametrization with leave_parametrized=False.
#   This restores module.weight to the RAW fine-tuned FP32 .original tensor (the
#   weights gradients actually reached), NOT the fake-quantized projection, and
#   reverts state_dict keys from 'parametrizations.weight.original' back to plain
#   'weight'. The temporary EMA/zero_point buffers vanish with the parametrization
#   module. This is exactly Route B: keep robust FP32 seed weights; real INT8
#   happens later in the onnx2tf export cell.
# ---------------------------------------------------------------------------
for module in patched_convs:
    if P.is_parametrized(module, 'weight'):
        P.remove_parametrizations(module, 'weight', leave_parametrized=False)

remaining = sum(1 for m in student.modules()
                if isinstance(m, nn.Conv2d) and P.is_parametrized(m, 'weight'))
assert remaining == 0, f'still parametrized convs: {remaining}'
bad = [k for k in student.state_dict().keys()
       if 'parametrizations' in k or k.endswith('.amax_ema') or k.endswith('.inited')]
assert not bad, f'quant artifacts leaked into state_dict: {bad[:6]}'
student.float()
print('[QAT] all parametrizations removed; state_dict is vanilla FP32')

# ---------------------------------------------------------------------------
# Save a PLAIN Ultralytics checkpoint (FP32), loadable like any normal YOLO .pt.
# Rebuild a fresh YOLO from WEIGHTS so it carries the correct yaml/args/names,
# load the fine-tuned FP32 state_dict, and write an Ultralytics-style ckpt dict
# MANUALLY in FP32. We deliberately do NOT use YOLO.save() because it does an
# unconditional deepcopy(model).half() -> the seed would land on disk as FP16,
# contradicting the FP32 contract. We preserve the original metadata and null
# 'ema' so the fine-tuned model is always the one Cell 5 loads.
# The saved model keeps the STOCK head forward (Detect.export=False). The
# training-time raw_head_forward truncation is intentionally NOT baked in:
# Cell 2's Ultralytics onnx2tf export does its own TFLite-correct head handling.
# ---------------------------------------------------------------------------
SAVE_PATH = 'yolov8s_qat.pt'
qat_yolo = YOLO(WEIGHTS)                          # fresh container with clean metadata
missing, unexpected = qat_yolo.model.load_state_dict(student.state_dict(), strict=False)
assert not missing and not unexpected, f'state_dict mismatch missing={missing} unexpected={unexpected}'
qat_yolo.model.float()

# Start from the metadata the fresh container loaded, then overlay the fine-tuned
# FP32 model and neutralize fields that could shadow it or bloat the file.
ckpt = dict(qat_yolo.ckpt) if getattr(qat_yolo, 'ckpt', None) else {}
ckpt['model'] = qat_yolo.model.float()           # FP32 fine-tuned weights
ckpt['ema'] = None                               # ensure 'model' is the loaded net
ckpt['optimizer'] = None
ckpt.setdefault('epoch', -1)
ckpt.setdefault('train_args', {})
torch.save(ckpt, SAVE_PATH)

# ---------------------------------------------------------------------------
# Confirmation: reload as a vanilla YOLO checkpoint to prove Cell 5 will work.
# ---------------------------------------------------------------------------
_reloaded = YOLO(SAVE_PATH)
n_params = sum(p.numel() for p in _reloaded.model.parameters())
_w = next(p for n, p in _reloaded.model.named_parameters() if n.endswith('.weight'))
print(f'[QAT] saved fine-tuned QAT seed checkpoint -> {SAVE_PATH}')
print(f'[QAT] reload OK: {type(_reloaded.model).__name__}, {n_params:,} params, '
      f'dtype={_w.dtype}, vanilla-loadable')
