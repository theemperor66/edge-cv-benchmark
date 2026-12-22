
import os,pickle,numpy as np,sys
os.chdir("/path/to/bsc-cv//export_yolo12")
from ai_edge_quantizer import quantizer,recipe
from ai_edge_quantizer.algorithm_manager import AlgorithmName
from ai_edge_litert.interpreter import Interpreter
X=np.load("calib.npy",mmap_mode="r")
def sc(p,k=3):
    it=Interpreter(model_path=p,num_threads=6); it.allocate_tensors(); I=it.get_input_details()[0]; S=[]
    for i in range(k): it.set_tensor(I["index"],np.asarray(X[i:i+1],np.float32)); it.invoke(); S.append([z for z in (it.get_tensor(d["index"]).copy() for d in it.get_output_details()) if 80 in z.shape[1:]][0])
    return np.stack(S)
for n,idx in (("yolo26n",23),("yolo12n",21)):
    src=f"{n}_s/{n}_s_float32.tflite"; cal=pickle.load(open(n+"_qsvmm.pkl","rb")); s0=sc(src); top=s0>.25; head=rf".*model\.{idx}/(?!.*(cv\d|one2)).*|^wa/(?!m/).*|.*(boxes|scores).*"
    for lab,ops in (("nothing",[]),("SOFTMAX",["SOFTMAX"]),("BATCH_MATMUL",["BATCH_MATMUL"]),("MUL",["MUL"]),("SPLIT+SLICE",["SPLIT","SLICE"]),("RESHAPE+TRANSPOSE",["RESHAPE","TRANSPOSE"]),("ADD",["ADD"]),("CONV",["CONV_2D","DEPTHWISE_CONV_2D"]),("SOFTMAX+BATCH_MATMUL",["SOFTMAX","BATCH_MATMUL"]),("SOFTMAX+BATCH_MATMUL+MUL",["SOFTMAX","BATCH_MATMUL","MUL"])):
        try:
            q=quantizer.Quantizer(src); q.load_quantization_recipe(recipe.static_wi8_ai8()); q.update_quantization_recipe(regex=head,operation_name="*",algorithm_key=AlgorithmName.NO_QUANTIZE)
            for o in ops: q.update_quantization_recipe(regex=".*attn.*",operation_name=o,algorithm_key=AlgorithmName.NO_QUANTIZE)
            for io in ("INPUT","OUTPUT"): q.update_quantization_recipe(regex=".*",operation_name=io,algorithm_key=AlgorithmName.NO_QUANTIZE)
            q.quantize(cal).export_model("/tmp/bis.tflite",overwrite=True); print(n,"attention in float:",lab,"| mean score",round(float(s0[top].mean()),3),"->",round(float(sc("/tmp/bis.tflite")[top].mean()),3),flush=True)
        except Exception as e: print(n,lab,"FAILED",str(e)[:160],flush=True)
