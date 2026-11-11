# Kriti v2 (teacher) transcribes every training clip plus the extra pool; Navya then learns from these labels.
# Sharded: SHARD/NSH env run several copies on one GPU (the RNNT greedy loop is single-core bound).
import os,sys,json,warnings,time,glob; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
import torch; torch.set_float32_matmul_precision("high")
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
SH,NSH=int(os.environ.get("SHARD",0)),int(os.environ.get("NSH",1))
rows={}
for f in ["/home/rani_beat/train_v5.json","/home/rani_beat/extra/extra_raw.json"]:
    for l in open(f):
        r=json.loads(l); p=r["audio_filepath"]
        if p not in rows and 0.3<=r["duration"]<=20: rows[p]=r["duration"]
done=set()
for f in glob.glob("/home/rani_beat/kd/kd_labels*.json"):
    for l in open(f):
        try: done.add(json.loads(l)["audio_filepath"])
        except Exception: pass
P=sorted(rows,key=lambda p:-rows[p]); P=[p for i,p in enumerate(P) if i%NSH==SH and p not in done]
print("CLIPS",len(P),"shard",SH,"of",NSH,flush=True)
m=EncDecHybridRNNTCTCBPEModel.restore_from("/home/rani_beat/ckpt/v4.nemo",map_location="cuda",strict=False); m.eval(); m.cur_decoder="rnnt"
tx=lambda h: h.text if hasattr(h,"text") else str(h)
out=open(f"/home/rani_beat/kd/kd_labels.s{SH}.json","a"); t0=time.time(); CH=8192
for i in range(0,len(P),CH):
    b=P[i:i+CH]
    o=m.transcribe(b,batch_size=768,language_id="ne",verbose=False,num_workers=4)
    for p,h in zip(b,(o[0] if isinstance(o,tuple) else o)):
        t=tx(h).strip()
        if t: out.write(json.dumps({"audio_filepath":p,"duration":rows[p],"text":t,"lang":"ne"},ensure_ascii=False)+"\n")
    out.flush(); print("KD",i+len(b),"/",len(P),round(time.time()-t0),"s",flush=True)
print("KDDONE",flush=True)
