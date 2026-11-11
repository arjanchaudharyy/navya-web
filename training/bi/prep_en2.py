# English (+ FLEURS Nepali train) for bilingual Navya. Writes audio as files and NeMo manifests.
# Each parquet shard is downloaded, unpacked, then deleted to keep disk use low.
import os,sys,io,re,json,glob,tarfile,csv,warnings; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
import pyarrow.parquet as pq, soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files
O="/home/rani_beat/bi"; os.makedirs(O+"/audio",exist_ok=True); os.makedirs(O+"/dl",exist_ok=True)
def norm_en(t):
    t=t.lower().replace("’","'"); t=re.sub(r"[^a-z' ]+"," ",t); return re.sub(r"\s+"," ",t).strip()
def shard(repo,fn,tag,man,acol="audio",tcol="text"):
    out=open(f"{O}/{man}","a"); p=hf_hub_download(repo,fn,repo_type="dataset",local_dir=O+"/dl"); n=h=0
    d=f"{O}/audio/{tag}"; os.makedirs(d,exist_ok=True)
    for b in pq.ParquetFile(p).iter_batches(batch_size=256,columns=[acol,tcol]):
        for a,t in zip(b.column(acol).to_pylist(),b.column(tcol).to_pylist()):
            t=norm_en(t or "")
            if len(t.split())<1: continue
            raw=a["bytes"]; ext=os.path.splitext(a.get("path") or "x.flac")[1] or ".flac"
            try: info=sf.info(io.BytesIO(raw))
            except Exception: continue
            dur=info.frames/info.samplerate
            if dur<0.5 or dur>20: continue
            f=f"{d}/{n:06d}{ext}"; open(f,"wb").write(raw); n+=1; h+=dur
            out.write(json.dumps({"audio_filepath":f,"duration":round(dur,3),"text":t,"lang":"en"})+"\n")
    os.remove(p); out.close(); print("SHARD",repo,fn,n,round(h/3600,2),"h",flush=True)
which=sys.argv[1]
if which.startswith("ls"):
    LS="openslr/librispeech_asr"; fs=list_repo_files(LS,repo_type="dataset")
    split,lo,hi={"ls360":("train.clean.360",20,999),"lsother":("train.other.500",int(os.environ.get("LO",0)),999)}[which]
    for i,fn in enumerate(sorted(x for x in fs if f"/{split}/" in x)):
        if lo<=i<hi: shard(LS,fn,f"ls_{split}_{i}",f"en_{which}.json")
else:
    PS="MLCommons/peoples_speech"; fs=sorted(x for x in list_repo_files(PS,repo_type="dataset") if x.startswith("clean/train-"))
    for i,fn in enumerate(fs[50:66]): shard(PS,fn,f"ps_{50+i}","en_ps2.json")
print("PREP2DONE",which,flush=True)
