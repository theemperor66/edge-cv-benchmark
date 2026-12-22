
import numpy as np
from ai_edge_litert.interpreter import Interpreter
X=np.load("/path/to/bsc-cv//export_yolo12/calib.npy",mmap_mode="r")
def out(p,i):
    it=Interpreter(model_path=p,num_threads=4); it.allocate_tensors(); I=it.get_input_details()[0]; it.set_tensor(I["index"],np.asarray(X[i:i+1],np.float32)); it.invoke()
    o=[it.get_tensor(d["index"]).copy() for d in it.get_output_details()]
    if len(o)==2: b=[z for z in o if 4 in z.shape[1:]][0]; s=[z for z in o if 80 in z.shape[1:]][0]; return b.reshape(4,-1) if b.shape[1]==4 else b[0].T, s[0] if s.shape[1]==80 else s[0].T
    z=o[0][0]; z=z if z.shape[0]==84 else z.T; return z[:4],z[4:]
for a,b in (("/path/to/bsc-cv//int8_models/yolo12s_int8.tflite","/path/to/bsc-cv//export_yolo12/yolo12s_dyn_int8.tflite"),("/path/to/bsc-cv//int8_models/yolov8s_int8.tflite","/path/to/bsc-cv//export_yolo12/yolov8s_dyn_int8.tflite")):
    f=b.replace("_dyn_int8.tflite","")+"_s/"+b.split("/")[-1].replace("_dyn_int8.tflite","_s_float32.tflite")
    for i in range(3):
        (bf,sf),(bo,so),(bn,sn)=out(f,i),out(a,i),out(b,i); t=sf>.25
        print(a.split("/")[-1],"img",i,"| FP32 max",round(float(sf.max()),3),"| old file max",round(float(so.max()),3),"score at FP32 detections",round(float(so[t].mean()),4),"| new dynamic file",round(float(sn[t].mean()),4),"of",round(float(sf[t].mean()),4),"| corr old",round(float(np.corrcoef(sf.ravel(),so.ravel())[0,1]),3),"new",round(float(np.corrcoef(sf.ravel(),sn.ravel())[0,1]),4),flush=True)
