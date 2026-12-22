
import os,sys,time,subprocess,shutil,re,numpy as np,torch
from ultralytics import YOLO
os.chdir("/path/to/bsc-cv//export_yolo12"); X=np.load("calib.npy",mmap_mode="r")
class W(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x):
        y=s.m(x); y=y[0] if isinstance(y,(tuple,list)) else y
        return y[:,:4]/640.0, y[:,4:]
for n in sys.argv[1:]:
    t=time.time()
    try:
        m=YOLO(n+".pt").model.float().eval()
        if getattr(m,"end2end",False): m.end2end=False
        m=m.fuse(); hd=m.model[-1]; hd.export=True; hd.format="onnx"; hd.dynamic=False; idx=hd.i
        torch.onnx.export(W(m),(torch.zeros(1,3,640,640),),n+"_s.onnx",opset_version=17,input_names=["images"],output_names=["boxes","scores"],dynamo=False)
        subprocess.run(["/path/to/bsc-cv//export_yolo12/venv/bin/onnxslim",n+"_s.onnx",n+"_s.onnx"],stdout=subprocess.DEVNULL)
        rc=subprocess.run(["/path/to/bsc-cv//export_yolo12/venv/bin/onnx2tf","-i",n+"_s.onnx","-o",n+"_s"],stdout=open(n+"_s.log","w"),stderr=subprocess.STDOUT,timeout=900).returncode
        src=f"{n}_s/{n}_s_float32.tflite"; print(n,"head",type(hd).__name__,idx,"onnx2tf rc",rc,round(time.time()-t),"s",flush=True)
        from ai_edge_quantizer import quantizer,recipe
        from ai_edge_quantizer.algorithm_manager import AlgorithmName
        from ai_edge_litert.interpreter import Interpreter
        import collections
        it=Interpreter(model_path=src); sg=it.get_signature_list(); key=next(iter(sg)); name=sg[key]["inputs"][0]
        q=quantizer.Quantizer(src); q.load_quantization_recipe(recipe.static_wi8_ai8())
        rx=rf".*model\.{idx}/(?!.*(cv\d|dfl|one2)).*|.*(boxes|scores).*"
        q.update_quantization_recipe(regex=rx,operation_name="*",algorithm_key=AlgorithmName.NO_QUANTIZE)
        for io in ("INPUT","OUTPUT"): q.update_quantization_recipe(regex=".*",operation_name=io,algorithm_key=AlgorithmName.NO_QUANTIZE)
        cal=q.calibrate({key:[{name:np.asarray(X[i:i+1],np.float32)} for i in range(300)]}); out=f"{n}_static_int8.tflite"
        q.quantize(cal).export_model(out,overwrite=True)
        def run(p):
            it=Interpreter(model_path=p,num_threads=4); it.allocate_tensors(); I=it.get_input_details()[0]; it.set_tensor(I["index"],np.asarray(X[:1],np.float32)); it.invoke()
            o=[it.get_tensor(d["index"]) for d in it.get_output_details()]; b=[z for z in o if 4 in z.shape[1:]][0]; s=[z for z in o if 80 in z.shape[1:]][0]; return b,s,it
        b0,s0,_=run(src); b1,s1,it=run(out); dt=collections.Counter(d["dtype"].__name__ for d in it.get_tensor_details()); ops=collections.Counter(o["op_name"] for o in it._get_ops_details())
        print(n,"OK",out,round(os.path.getsize(out)/1e6,1),"MB | max score",round(float(s0.max()),3),"->",round(float(s1.max()),3),"| box MAE px",round(float(np.abs(b0-b1).mean()*640),2),"| tensors",dict(dt),"| ops",{k:ops[k] for k in ("CONV_2D","BATCH_MATMUL","QUANTIZE","DEQUANTIZE","SOFTMAX") if k in ops},round(time.time()-t),"s",flush=True)
    except Exception as e:
        import traceback; print(n,"FAILED",type(e).__name__,str(e)[:500],traceback.format_exc()[-400:],flush=True)
print("NORM_DONE",flush=True)
