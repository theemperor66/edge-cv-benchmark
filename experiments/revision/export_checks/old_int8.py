
import subprocess,os,time,sys
os.chdir("/path/to/bsc-cv//export_yolo12")
while subprocess.run("ps axo command | grep old_conv.py | grep -v grep | grep -q python",shell=True).returncode==0: time.sleep(3)
for n in ("yolo12s",):
    t=time.time(); o=n+"_old1288_int8"
    try:
        rc=subprocess.run([sys.executable,"-m","onnx2tf","-i",n+"_s.onnx","-o",o,"-n","-odrqt","-oiqt","-qt","per-channel","-cind","images","calib.npy","[[[[0,0,0]]]]","[[[[1,1,1]]]]"],stdout=open(o+".log","w"),stderr=subprocess.STDOUT,timeout=3600).returncode
        print(n,"rc",rc,round(time.time()-t),"s",sorted((f,round(os.path.getsize(o+"/"+f)/1e6,1)) for f in os.listdir(o) if f.endswith(".tflite")) if os.path.isdir(o) else None,flush=True)
    except subprocess.TimeoutExpired: print(n,"TIMEOUT 3600 s",[f for f in os.listdir(o) if f.endswith(".tflite")] if os.path.isdir(o) else None,flush=True)
print("OLDINT8_DONE",flush=True)
