import sys, glob, cv2, time, os, statistics as st
sys.path.insert(0,'.')
import torch, psutil
from src.models.model_factory import create_detector
im=[cv2.imread(p) for p in sorted(glob.glob('bench_images/*.jpg'))[:4]]
p=psutil.Process()
m=sys.argv[1]; n=int(sys.argv[2])
d=create_detector(m, variant='fp32', confidence_threshold=0.25); d.warmup(num_iterations=3)
a=p.cpu_times(); t=time.time(); L=[]
for i in range(n):
    x=time.perf_counter(); d.predict(im[i%4]); L.append((time.perf_counter()-x)*1e3)
b=p.cpu_times(); w=time.time()-t
print('RES', os.environ.get('TAG',''), m, 'median', round(st.median(L)), 'min', round(min(L)), 'max', round(max(L)), 'busy cores', round((b.user+b.system-a.user-a.system)/w,2), 'torch threads', torch.get_num_threads(), flush=True)
