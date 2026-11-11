#!/bin/bash
export HOME=/home NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd /home/rani_beat
until grep -q PREPDONE bi/prep.log; do sleep 30; done
python3 - <<'PY'
import json,re
with open("bi/ne_fleurs_clean.json","w") as o:
    for l in open("bi/ne_fleurs_train.json"):
        r=json.loads(l); t=re.sub(r"[^ऀ-ॣ०-ॿ ]+"," ",r["text"]); t=re.sub(r"\s+"," ",t).strip()
        if t: r["text"]=t; o.write(json.dumps(r,ensure_ascii=False)+"\n")
PY
python bi/make_tok.py > bi/tok.log 2>&1 || exit 1
TRAIN=kd/train_kd.json,bi/ne_fleurs_clean.json,bi/en_train.json TOK=bi/tok INIT=small/kd5.nemo OUTD=/home/rani_beat/bi LR=1.5e-3 WARM=3000 python bi/train_bi.py 128 12 4 bi5 14 > bi/bi5.log 2>&1
echo BITRAINDONE >> bi/prep.log
