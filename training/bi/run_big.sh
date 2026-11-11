#!/bin/bash
export HOME=/home NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd /home/rani_beat
TRAIN=bi/train_big.json TOK=bi/tok OUTD=/home/rani_beat/bi BS=64 PREC=32-true ACC=4 LR=1e-3 WARM=2000 python bi/train_bi.py 256 16 4 nb26 9 > bi/nb26.log 2>&1
echo BIGTRAINDONE >> bi/prep.log
