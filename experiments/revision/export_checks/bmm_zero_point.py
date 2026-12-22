"""Minimal test: INT8 x INT8 BATCH_MATMUL with runtime operands, XNNPACK against the reference kernel and against the formula, for several zero points."""
import tempfile,sys,numpy as np,flatbuffers,importlib.metadata as md
from pathlib import Path
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter, OpResolverType
print("LiteRT",md.version("ai-edge-litert"),flush=True)
def Q(s,z,d=0): q=fb.QuantizationParametersT(); q.scale=[float(x) for x in s]; q.zeroPoint=[int(x) for x in z]; q.quantizedDimension=d; return q
def build(T,ops,i,o):
    m=fb.ModelT(); m.version=3; b0=fb.BufferT(); m.buffers=[b0]; g=fb.SubGraphT(); g.name="main"; g.tensors=[]
    for n,s,t,q in T: x=fb.TensorT(); x.name=n; x.shape=s; x.type=t; x.buffer=0; x.quantization=q; g.tensors.append(x)
    m.operatorCodes=[]; g.operators=[]
    for c,a,b,bt,bo in ops:
        oc=fb.OperatorCodeT(); oc.builtinCode=c; oc.deprecatedBuiltinCode=min(c,127); oc.version=1; m.operatorCodes.append(oc); p=fb.OperatorT(); p.opcodeIndex=len(m.operatorCodes)-1; p.inputs=a; p.outputs=b; p.builtinOptionsType=bt; p.builtinOptions=bo; g.operators.append(p)
    g.inputs=i; g.outputs=o; m.subgraphs=[g]; B=flatbuffers.Builder(4096); B.Finish(m.Pack(B),b"TFL3"); return bytes(B.Output())
def bo(asym): b=fb.BatchMatMulOptionsT(); b.adjX=False; b.adjY=False; b.asymmetricQuantizeInputs=asym; return b
F,I=fb.TensorType.FLOAT32,fb.TensorType.INT8; BM=fb.BuiltinOperator.BATCH_MATMUL; OB=fb.BuiltinOptions.BatchMatMulOptions
g=np.random.default_rng(0); a8=g.integers(-100,100,(1,2,8,8)).astype(np.int8); b8=g.integers(-100,100,(1,2,8,8)).astype(np.int8)
def go(za,zb,k):
    m=build([("a",[1,2,8,8],I,Q([.02],[za])),("b",[1,2,8,8],I,Q([.03],[zb])),("y",[1,2,8,8],I,Q([.4],[0]))],[(BM,[0,1],[2],OB,bo(False))],[0,1],[2]); p=Path(tempfile.mkdtemp())/"m.tflite"; p.write_bytes(m)
    t=Interpreter(model_path=str(p),num_threads=1,experimental_op_resolver_type=getattr(OpResolverType,k)); t.allocate_tensors(); d=t.get_input_details(); t.set_tensor(d[0]["index"],a8); t.set_tensor(d[1]["index"],b8); t.invoke(); return t.get_tensor(t.get_output_details()[0]["index"]).astype(int)
def calc(za,zb): return np.clip(np.round(((a8.astype(int)-za)@(b8.astype(int)-zb))*(.02*.03/.4)),-128,127).astype(int)
for za,zb in ((0,0),(20,0),(0,-5),(0,50),(0,-128),(20,-128)):
    x,r=go(za,zb,"AUTO"),go(za,zb,"BUILTIN_REF"); print(f"zero points a={za:4d} b={zb:4d} | reference = formula: {abs(r-calc(za,zb)).max()<=1} | XNNPACK = formula: {abs(x-calc(za,zb)).max()<=1} | XNNPACK = formula with b zero point 0: {abs(x-calc(za,0)).max()<=1}",flush=True)
