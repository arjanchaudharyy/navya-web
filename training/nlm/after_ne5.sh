#!/bin/bash
export HOME=/home NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd /home/rani_beat/nlm
until [ -f /home/rani_beat/ne/ne5.nemo ]; do sleep 60; done; sleep 20
python dump_lp.py /home/rani_beat/ne/ne5.nemo ne5.pkl > ne5_dump.log 2>&1
python beam.py ne5.pkl none dev,neptel,fleurs 0:0 2>&1 | grep LMRES > ne5_lm.log
python beam.py ne5.pkl p4b.arpa dev 0.3:0,0.5:0.5,0.7:1,0.9:1.5 2>&1 | grep LMRES >> ne5_lm.log
python beam.py ne5.pkl p4b.arpa neptel,fleurs 0.5:0.5,0.7:1 2>&1 | grep LMRES >> ne5_lm.log
echo NE5LMDONE >> ne5_lm.log
