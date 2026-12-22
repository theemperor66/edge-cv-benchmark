import builtins
def print(*a,**k):
    with open('/tmp/nas_res.txt','a') as fh: fh.write(' '.join(map(str,a))+'\n')
import sys  # BLOCKTF
for k_ in ('tensorflow','tensorboard.compat.tf'): sys.modules[k_]=None

import torch, torch.nn as nn, sys
def count(m, s=640):
    tot=[0]; hs=[]
    def h(mod,i,o):
        if isinstance(mod,(nn.Conv2d,nn.ConvTranspose2d)):
            k=mod.kernel_size[0]*mod.kernel_size[1]
            if isinstance(mod,nn.ConvTranspose2d): tot[0]+=i[0].shape[2]*i[0].shape[3]*k*mod.in_channels*mod.out_channels//mod.groups
            else: tot[0]+=o.shape[2]*o.shape[3]*k*mod.in_channels*mod.out_channels//mod.groups
        elif isinstance(mod,nn.Linear): tot[0]+=o.numel()*mod.in_features
    for x in m.modules(): hs.append(x.register_forward_hook(h))
    m.eval()
    with torch.no_grad(): m([torch.zeros(3,s,s)] if "SSD" in type(m).__name__ else torch.zeros(1,3,s,s))
    [x.remove() for x in hs]; return tot[0]/1e9, sum(p.numel() for p in m.parameters())/1e6
try:
    from ultralytics import YOLO
    for n in ("yolov5s","yolov8n","yolov8s"):
        mm=YOLO(n+".yaml").model; print(n,"GMACs %.2f params %.2f M"%count(mm))
except Exception as e: print("ultralytics:",repr(e)[:300])

try:
    from ultralytics import RTDETR
    print("rtdetr-l GMACs %.2f params %.2f M"%count(RTDETR("rtdetr-l.yaml").model))
except Exception as e: print("rtdetr failed",repr(e)[:200])
try:
    import torchvision
    mv=torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
    print("mobilenetv3_ssd@320 GMACs %.2f params %.2f M"%count(mv,320))
except Exception as e: print("ssdlite failed",repr(e)[:200])
try:
    from transformers import DetrConfig, DetrForObjectDetection
    md=DetrForObjectDetection(DetrConfig(use_pretrained_backbone=False))
    print("detr-r50@800 GMACs %.2f params %.2f M (conv+linear only)"%count(md,800))
except Exception as e: print("detr failed",repr(e)[:200])


try:
    from super_gradients.training import models
    m=models.get("yolo_nas_s",num_classes=80)
    print("yolo_nas_s as built: GMACs %.2f params %.2f M"%count(m))
    try:
        m.prep_model_for_conversion(input_size=(1,3,640,640)); print("yolo_nas_s fused/deploy: GMACs %.2f params %.2f M"%count(m))
    except Exception as e: print("fuse failed",repr(e)[:200])
except Exception as e: print("super_gradients:",repr(e)[:300])

print("DONE")
