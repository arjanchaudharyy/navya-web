# English (+ FLEURS Nepali train) for bilingual Navya. Writes audio as files and NeMo manifests.
# Each parquet shard is downloaded, unpacked, then deleted to keep disk use low.
import os,sys,io,re,json,glob,tarfile,csv,warnings; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
import pyarrow.parquet as pq, soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files
O="/home/rani_beat/bi"; os.makedirs(O+"/audio",exist_ok=True); os.makedirs(O+"/dl",exist_ok=True)
def norm_en(t):
    t=t.lower().replace("’","'"); t=re.sub(r"[^a-z' ]+"," ",t); return re.sub(r"\s+"," ",t).strip()
# FLEURS: English test (eval) and Nepali train (extra human-labelled Nepali)
for lang,split,man,en in [("en_us","test","en_test_fleurs.json",True),("ne_np","train","ne_fleurs_train.json",False)]:
    tsv=hf_hub_download("google/fleurs",f"data/{lang}/{split}.tsv",repo_type="dataset",local_dir=O+"/dl")
    tg=hf_hub_download("google/fleurs",f"data/{lang}/audio/{split}.tar.gz",repo_type="dataset",local_dir=O+"/dl")
    d=f"{O}/audio/fleurs_{lang}_{split}"; os.makedirs(d,exist_ok=True); tarfile.open(tg).extractall(d)
    files={os.path.basename(x):x for x in glob.glob(d+"/**/*.wav",recursive=True)}; seen=set(); n=0
    with open(f"{O}/{man}","w") as out:
        for r in csv.reader(open(tsv),delimiter="\t",quoting=csv.QUOTE_NONE):
            if r[1] in seen or r[1] not in files: continue
            seen.add(r[1]); f=files[r[1]]; info=sf.info(f); dur=info.frames/info.samplerate
            t=norm_en(r[2]) if en else r[2].strip()
            if not t or dur>20: continue
            out.write(json.dumps({"audio_filepath":f,"duration":round(dur,3),"text":t,"lang":"en" if en else "ne"},ensure_ascii=False)+"\n"); n+=1
    os.remove(tg); print("FLEURS",lang,split,n,flush=True)
print("PREPDONE",flush=True)
