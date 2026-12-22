"""Same INT8 files in two LiteRT versions: max class score per cell against FP32, 10 random val2017 images (seed 1). Result: litert_version_check.txt"""
import sys; sys.modules["tensorflow"]=None
import glob,numpy as np,random,importlib.metadata as md
from ai_edge_litert.interpreter import Interpreter
from PIL import Image
print("ai-edge-litert",md.version("ai-edge-litert"),flush=True)
F=sorted(glob.glob("/path/to/bsc-cv/datasets/coco_val/**/*.jpg",recursive=True)); random.seed(1); F=random.sample(F,10)
def img(f):
    i=Image.open(f).convert("RGB"); s=640/max(i.size); i=i.resize((round(i.width*s),round(i.height*s))); c=Image.new("RGB",(640,640),(114,114,114)); c.paste(i,((640-i.width)//2,(640-i.height)//2)); return np.asarray(c,np.float32)[None]/255
X=[img(f) for f in F]
def run(p):
    t=Interpreter(model_path=p,num_threads=4); t.allocate_tensors(); a=t.get_input_details()[0]; O=t.get_output_details(); r=[]
    for x in X:
        if a["dtype"]!=np.float32: s,z=a["quantization"]; x=np.clip(np.round(x/s+z),-128,127).astype(a["dtype"])
        t.set_tensor(a["index"],x); t.invoke(); v=[]
        for o in O:
            y=t.get_tensor(o["index"]).astype(np.float32); q=o["quantization"]
            if o["dtype"]!=np.float32 and q[0]: y=(y-q[1])*q[0]
            if 80 in y.shape or 84 in y.shape:
                y=np.moveaxis(y[0],[k for k,n in enumerate(y[0].shape) if n in (80,84)][0],-1); v.append(y[...,-80:])
        r.append(v[0].reshape(-1,80))
    return r
import os
for m in ("yolo12n","yolo12s","yolo26n","yolo26s"):
    fp=f"/path/to/bsc-cv//export_yolo12/{m}_s/{m}_s_float32.tflite"; ref=run(fp)
    for v in ("static","mmfp"):
        p=f"/path/to/bsc-cv//export_yolo12/{m}_{v}_int8.tflite"
        if not os.path.exists(p): continue
        q=run(p); c=[np.corrcoef(a.max(1),b.max(1))[0,1] for a,b in zip(ref,q)]; print(m,v,"max score fp32 %.2f int8 %.2f"%(np.mean([a.max() for a in ref]),np.mean([a.max() for a in q])),"corr min %.3f mean %.3f"%(min(c),np.mean(c)),"cells>0.25",sum((a.max(1)>.25).sum() for a in ref),sum((a.max(1)>.25).sum() for a in q),flush=True)
