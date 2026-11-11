# Synthetic code-switching: glue short English and Nepali clips into one utterance
# (en+ne, ne+en, en+ne+en, ne+en+ne) so the model learns to switch language mid-stream.
import json,random,sys,os,numpy as np,soundfile as sf
from scipy.signal import resample_poly
from multiprocessing import Pool
N=int(sys.argv[1]); O="/home/rani_beat/bi/mix2"; os.makedirs(O,exist_ok=True)
def load(fs,maxd):
    out=[]
    for f in fs:
        for l in open(f):
            r=json.loads(l)
            if 0.8<=r["duration"]<=maxd and r["text"].strip(): out.append((r["audio_filepath"],r["text"].strip(),r["duration"]))
    return out
EN=load(["/home/rani_beat/bi/en_ls360.json","/home/rani_beat/bi/en_lsother.json","/home/rani_beat/bi/en_ps2.json"],8.0)
NE=load(["/home/rani_beat/kd/train_kd.json","/home/rani_beat/bi/ne_fleurs_clean.json"],8.0)
print("pool en",len(EN),"ne",len(NE),flush=True)
PAT=[("en","ne")]*35+[("ne","en")]*35+[("en","ne","en")]*15+[("ne","en","ne")]*15
def rd(p):
    a,sr=sf.read(p,dtype="float32",always_2d=True); a=a.mean(1)
    if sr!=16000: a=resample_poly(a,16000,sr).astype("float32")
    return a
def job(i):
    rng=random.Random(i*15485863+3); pat=rng.choice(PAT)
    parts=[];texts=[];tot=0
    for lang in pat:
        for _ in range(20):
            p,t,d=rng.choice(EN if lang=="en" else NE)
            if tot+d<=19: break
        else: continue
        try: a=rd(p)
        except Exception: return None
        a=a/(np.sqrt((a**2).mean())+1e-6)*10**(rng.uniform(-30,-18)/20)  # random level so loudness is not a cue
        if parts: parts.append(np.zeros(int(16000*rng.uniform(0.05,0.35)),"float32"))
        parts.append(a); texts.append(t); tot+=d
    if len(texts)<2: return None
    a=np.concatenate(parts)
    if rng.random()<0.4: a=resample_poly(resample_poly(a,1,2),2,1).astype("float32")  # whole mix through an 8 kHz phone band
    a=np.clip(a,-1,1); f=f"{O}/{i//2000:03d}/{i:06d}.flac"; os.makedirs(os.path.dirname(f),exist_ok=True); sf.write(f,a,16000)
    return json.dumps({"audio_filepath":f,"duration":round(len(a)/16000,3),"text":" ".join(texts),"lang":"mix"},ensure_ascii=False)
with Pool(16) as pl, open("/home/rani_beat/bi/mix2.json","w") as o:
    for k,r in enumerate(pl.imap_unordered(job,range(N),chunksize=64)):
        if r: o.write(r+"\n")
        if k%10000==0: print("MIX",k,flush=True)
print("MIXDONE",flush=True)
