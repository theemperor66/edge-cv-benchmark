
import collections,glob,os,hashlib
from ai_edge_litert.interpreter import Interpreter
for p in sorted(glob.glob("/path/to/bsc-cv//int8_models/*.tflite")+glob.glob("/path/to/bsc-cv//int8_models_v2/*.tflite")+glob.glob("/path/to/bsc-cv//weights/pqt_models/*.tflite")):
    try:
        it=Interpreter(model_path=p); D={d["index"]:d for d in it.get_tensor_details()}; c=collections.Counter()
        for o in it._get_ops_details():
            n=o["op_name"]
            if n in ("CONV_2D","DEPTHWISE_CONV_2D","BATCH_MATMUL","SOFTMAX","ADD","MUL","CONCATENATION","LOGISTIC"):
                i=[D[x]["dtype"].__name__ for x in o["inputs"] if x in D]; c[(n,"in "+(i[0] if i else "?"),("w "+i[1]) if n.endswith("CONV_2D") and len(i)>1 else "","out "+D[o["outputs"][0]]["dtype"].__name__)]+=1
        k=collections.Counter(o["op_name"] for o in it._get_ops_details()); I,O=it.get_input_details()[0],it.get_output_details()
        print("==",os.path.relpath(p,"/path/to/bsc-cv/"),round(os.path.getsize(p)/1e6,1),"MB sha",hashlib.sha256(open(p,"rb").read()).hexdigest()[:10],"in",I["dtype"].__name__,"out",[x["dtype"].__name__ for x in O],"QUANTIZE",k["QUANTIZE"],"DEQUANTIZE",k["DEQUANTIZE"])
        for a,b in sorted(c.items()): print("    ",*a,":",b)
    except Exception as e: print("==",p,"ERR",str(e)[:100])
