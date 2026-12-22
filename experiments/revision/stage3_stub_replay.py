#!/usr/bin/env python3
"""Replays the ORIGINAL Stage-3 task functions (pi_worker._throughput_task / _indexing_task) off-device with a detector of exactly
constant latency (busy wait). Both loops do the same work, so any throughput difference comes from the measurement code.
Timing-based, hence not bit-reproducible; the conclusion (detection-only window up to ~0.5 s longer) is. Needs BSC_CV_ROOT.
Usage: python3 stage3_stub_replay.py [latency_s=0.23] [window_s=15] [repetitions=6]
Output: stages_experiments/revision/stage3_stub_replay.json"""
import sys, os, json, time, types, argparse, tempfile, importlib.util as ilu
OUT=os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')),'stages_experiments','revision','stage3_stub_replay.json')
CODE=os.path.expanduser(os.environ.get('BSC_CV_ROOT','~/code/bsc-cv')); os.chdir(CODE); sys.path.insert(0,CODE)
pkg=types.ModuleType('src.models'); pkg.__path__=[os.path.join(CODE,'src/models')]; sys.modules['src.models']=pkg
s=ilu.spec_from_file_location('pw',os.path.join(CODE,'scripts/pi_worker.py')); pw=ilu.module_from_spec(s); s.loader.exec_module(pw)
av=sys.argv[1:]+['0.23','15','6'][len(sys.argv)-1:]; LAT=float(av[0]); D=float(av[1]); REP=int(av[2]); rows=[]
class Stub:                       # detector with exactly constant latency (busy wait), one empty result per call
    def warmup(self,num_iterations=0): pass
    def predict(self,img):
        t=time.perf_counter()
        while time.perf_counter()-t<LAT: pass
        return []
pw._create_detector=lambda **k: Stub()
import inspect
names=[n for n in dir(pw) if n.endswith('_task')]; print(names, file=sys.stderr)
th=[getattr(pw,n) for n in names if 'throughput' in n][0]; ix=pw._indexing_task
for r in range(REP):
    a=argparse.Namespace(model='yolov8s',variant='int8',width=640,height=480,duration=D,warmup_iters=0,confidence=.25,await_start=False,start_delay=0,seed=42+r,emit_samples=False,
        db_path=os.path.join(tempfile.mkdtemp(),'x.db'),batch_size=1000,vector_dim=0,reset_db=True,disable_indices=False,config='/nonexistent')
    x=th(a); y=ix(a)
    rows.append(dict(window_det_only_s=round(x['timing']['measurement_duration_sec'],3), images_det_only=x['inference']['num_inferences'],
        window_with_indexing_s=round(y['timing']['measurement_duration_sec'],3), images_with_indexing=y['inference']['num_inferences'],
        extra_time_s=round(x['timing']['measurement_duration_sec']-y['timing']['measurement_duration_sec'],3), apparent_gain_pct=round(100*(y['inference']['inference_rate']/x['inference']['inference_rate']-1),2)))
    print(rows[-1],flush=True)
json.dump(dict(latency_s=LAT,window_s=D,rows=rows,mean_apparent_gain_pct=round(sum(r['apparent_gain_pct'] for r in rows)/len(rows),2)),open(OUT,'w'),indent=1)
