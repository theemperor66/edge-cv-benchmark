
import numpy as np,glob,sys
from ai_edge_litert.interpreter import Interpreter
X=np.load("/path/to/bsc-cv//export_yolo12/calib.npy",mmap_mode="r")
def out(p,i):
    it=Interpreter(model_path=p,num_threads=4); it.allocate_tensors(); I=it.get_input_details()[0]; it.set_tensor(I["index"],np.asarray(X[i:i+1],np.float32)); it.invoke()
    o=[it.get_tensor(d["index"]).copy() for d in it.get_output_details()]; s=[z for z in o if 80 in z.shape[1:]][0]; return s[0] if s.shape[1]==80 else s[0].T
for n in ("yolov8n","yolo12n","yolo12s"):
    for p in sorted(glob.glob(f"/path/to/bsc-cv//export_yolo12/{n}_old1288/*float32.tflite")):
        r=[]
        for i in range(3):
            a,b=out(f"/path/to/bsc-cv//export_yolo12/{n}_s/{n}_s_float32.tflite",i),out(p,i); r.append((round(float(np.corrcoef(a.ravel(),b.ravel())[0,1]),4),round(float(np.abs(a-b).max()),4)))
        print(n,"onnx2tf 1.28.8 FP32 vs 2.6.9 FP32 | (correlation, max deviation) for 3 images",r,flush=True)
