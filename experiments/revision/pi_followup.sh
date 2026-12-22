#!/bin/bash
# last block of the session, runs detached on the Pi; order = priority, hard limits per step
exec > ~/followup.log 2>&1
cd ~/bsc-cv; export HF_HOME=/tmp/hf
CF=~/miniconda3/envs/bsc-cf/bin/python; CV=~/miniconda3/envs/bsc-cv/bin/python
( while :; do echo $(date +%s.%N),$(cat /sys/class/thermal/thermal_zone0/temp),$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq),$(vcgencmd get_throttled | cut -d= -f2),$(vcgencmd measure_clock arm | cut -d= -f2); sleep 1; done > ~/pi_state_followup.csv ) & MON=$!
cool(){ for i in $(seq 1 25); do [ $(cat /sys/class/thermal/thermal_zone0/temp) -lt 56000 ] && break; sleep 3; done; }
echo "PHASE wait1e6 $(date +%T)"
END=$(date -d "09:12:00" +%s)
while kill -0 619052 2>/dev/null; do [ $(date +%s) -ge $END ] && { echo "CUT 1e6"; kill -INT 619052; sleep 3; kill -9 619052 2>/dev/null; break; }; sleep 2; done
$CF -c "import sqlite3; c=sqlite3.connect('results/scaling/scaling_1000000.db'); print('rows', c.execute('select count(*) from detections').fetchone())"
echo "PHASE vec $(date +%T)"; timeout 170 $CF scripts/pi_vec_neon.py ~/pi_vec_neon.csv results/scaling/scaling_100000.db results/scaling/scaling_1000000.db
A="scripts/pi_clip_latency.py --images coco200 --reps 3 --duration 8 --warmup 2 --components img_embed_b1,img_embed_b8,text_embed"
cool; echo "PHASE clip_cf $(date +%T)"; OPENBLAS_NUM_THREADS=1 timeout 200 $CF $A --out ~/pi_clip_latency_cf.csv | grep -E "meta|summary|ms/item"
cool; echo "PHASE clip_cv $(date +%T)"; timeout 200 $CV $A --out ~/pi_clip_latency_cv.csv | grep -E "meta|summary|ms/item"
kill $MON; echo "FOLLOWUP_DONE $(date +%T)"
