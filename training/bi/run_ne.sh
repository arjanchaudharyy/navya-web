#!/bin/bash
export HOME=/home NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd /home/rani_beat
TRAIN=kd/train_kd.json,bi/ne_fleurs_clean.json TOK=small/ne_tok INIT=bi/bi5.nemo OUTD=/home/rani_beat/ne BS=64 LR=8e-4 WARM=1500 python bi/train_bi.py 128 12 4 ne5 10 > ne/ne5.log 2>&1
