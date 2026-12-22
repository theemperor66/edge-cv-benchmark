
import os,sys,time,pickle,collections,numpy as np,torch
os.chdir("/path/to/bsc-cv//export_yolo12")
from ultralytics import YOLO
from ai_edge_quantizer import quantizer,recipe
from ai_edge_quantizer.algorithm_manager import AlgorithmName
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import calibrator
from ai_edge_quantizer.utils import calibration_utils as cu
k_=0                                                  # true min/max over all calibration images (as the LiteRT converter) instead of the default moving average
for o_ in vars(calibrator.Calibrator).values():
    if callable(o_) and getattr(o_,"__defaults__",None) and cu.moving_average_update in o_.__defaults__:
        o_.__defaults__=tuple(cu.min_max_update if d is cu.moving_average_update else d for d in o_.__defaults__); k_+=1
assert k_>=1,"update function not found"; print("min-max calibration set in",k_,"method(s)",flush=True)
X=np.load("calib.npy",mmap_mode="r")
def run(p,k=3):
    it=Interpreter(model_path=p,num_threads=4); it.allocate_tensors(); I=it.get_input_details()[0]; B,S=[],[]
    for i in range(k):
        it.set_tensor(I["index"],np.asarray(X[i:i+1],np.float32)); it.invoke(); o=[it.get_tensor(d["index"]).copy() for d in it.get_output_details()]
        B.append([z for z in o if 4 in z.shape[1:]][0]); S.append([z for z in o if 80 in z.shape[1:]][0])
    return np.stack(B),np.stack(S),it
for n in sys.argv[1:]:
    t=time.time()
    try:
        src=f"{n}_s/{n}_s_float32.tflite"; idx=YOLO(n+".pt").model.model[-1].i; it=Interpreter(model_path=src); sg=it.get_signature_list(); key=next(iter(sg)); name=sg[key]["inputs"][0]; pk=n+"_qsvmm.pkl"
        if not os.path.exists(pk):
            q=quantizer.Quantizer(src); q.load_quantization_recipe(recipe.static_wi8_ai8()); cal=q.calibrate({key:[{name:np.asarray(X[i:i+1],np.float32)} for i in range(300)]}); pickle.dump(cal,open(pk,"wb")); print(n,"calibrated",round(time.time()-t),"s",flush=True)
        cal=pickle.load(open(pk,"rb")); head=rf".*model\.{idx}/(?!.*(cv\d|one2)).*|^wa/(?!m/).*|.*(boxes|scores).*"; b0,s0,_=run(src); top=s0>0.25
        for var,rx in (("dyn",None),("static",head),("mmfp",head)):
            q=quantizer.Quantizer(src); q.load_quantization_recipe(recipe.dynamic_wi8_afp32() if var=="dyn" else recipe.static_wi8_ai8())
            if var!="dyn":
                q.update_quantization_recipe(regex=rx,operation_name="*",algorithm_key=AlgorithmName.NO_QUANTIZE)
                if var=="mmfp": q.update_quantization_recipe(regex=".*",operation_name="BATCH_MATMUL",algorithm_key=AlgorithmName.NO_QUANTIZE)
                for io in ("INPUT","OUTPUT"): q.update_quantization_recipe(regex=".*",operation_name=io,algorithm_key=AlgorithmName.NO_QUANTIZE)
            out=f"{n}_{var}_int8.tflite"; q.quantize(None if var=="dyn" else cal).export_model(out,overwrite=True); b1,s1,it=run(out); ops=collections.Counter(o["op_name"] for o in it._get_ops_details())
            a=(s0.max(-2)>0.25) if s0.shape[-2]==80 else (s0.max(-1)>0.25); d=np.abs(b0-b1).mean(-2 if b0.shape[-2]==4 else -1)*640
            print(n,var,"OK",round(os.path.getsize(out)/1e6,1),"MB | mean score of FP32 detections",round(float(s0[top].mean()),3),"->",round(float(s1[top].mean()),3),"| box error of detections px",round(float(d[a].mean()),2),"| ops",{k:ops[k] for k in ("CONV_2D","BATCH_MATMUL","SOFTMAX","QUANTIZE","DEQUANTIZE") if k in ops},round(time.time()-t),"s",flush=True)
            if var=="static" and not ops["BATCH_MATMUL"]: break
    except Exception as e: print(n,"FAILED",type(e).__name__,str(e)[:500],flush=True)
