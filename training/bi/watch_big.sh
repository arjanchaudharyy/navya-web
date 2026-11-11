#!/bin/bash
export HOME=/home NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd /home/rani_beat/bi
while true; do
  for c in nb26_e*.nemo nb26.nemo; do [ -f "$c" ] || continue; grep -q "^$c" results_bi.tsv 2>/dev/null && continue; sleep 30; python eval_bi.py "/home/rani_beat/bi/$c" >> watch.log 2>&1; done
  sleep 120
done
