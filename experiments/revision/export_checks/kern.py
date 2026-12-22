
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType as R
X=np.load("/path/to/bsc-cv//export_yolo12/calib.npy",mmap_mode="r")
def sc(p,r,k=3):
    it=Interpreter(model_path=p,num_threads=6,experimental_op_resolver_type=r); it.allocate_tensors(); I=it.get_input_details()[0]; S=[]
    for i in range(k): it.set_tensor(I["index"],np.asarray(X[i:i+1],np.float32)); it.invoke(); S.append([z for z in (it.get_tensor(d["index"]).copy() for d in it.get_output_details()) if 80 in z.shape[1:]][0])
    return np.stack(S)
for n in ("yolo26n","yolo12n","yolov8s"):
    s0=sc(f"/path/to/bsc-cv//export_yolo12/{n}_s/{n}_s_float32.tflite",R.AUTO); t=s0>.25
    for l,r in (("XNNPACK (default)",R.AUTO),("optimised kernels without XNNPACK",R.BUILTIN_WITHOUT_DEFAULT_DELEGATES),("reference kernels",R.BUILTIN_REF)):
        try: print(n,"static INT8 |",l,"| mean score",round(float(s0[t].mean()),3),"->",round(float(sc(f"/path/to/bsc-cv//export_yolo12/{n}_static_int8.tflite",r,3 if r!=R.BUILTIN_REF else 1)[t if r!=R.BUILTIN_REF else t[:1]].mean() if r!=R.BUILTIN_REF else sc(f"/path/to/bsc-cv//export_yolo12/{n}_static_int8.tflite",r,1)[t[:1]].mean()),3),flush=True)
        except Exception as e: print(n,l,"ERR",str(e)[:160],flush=True)
