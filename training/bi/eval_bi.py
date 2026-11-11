# Bilingual Navya scorecard: Nepali (dev_tel, NepTel 0.2, FLEURS ne) + English (LibriSpeech test-clean, FLEURS en)
# + script confusion (Latin words in Nepali output, Devanagari words in English output).
import os,sys,json,re,csv,warnings; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
sys.path.insert(0,"/home/kriti/neptel02/rani-asr/eval"); import score_v02 as S
import nemo.collections.asr as na
p=sys.argv[1]; tag=os.path.basename(p); O="/home/rani_beat/bi"
m=na.models.ASRModel.restore_from(p,map_location="cuda"); m.eval()
tx=lambda h: h.text if hasattr(h,"text") else str(h)
def run(files,bs=16):
    o=m.transcribe(files,batch_size=bs); o=o[0] if isinstance(o,tuple) else o; return [tx(h) for h in o]
def wer_ne(R,H):
    e=n=0
    for r,h in zip(R,H): r=S.normalize(r).split(); e+=S.edits(r,S.normalize(h).split()); n+=len(r)
    return round(100*e/n,2)
def wer_en(R,H):
    e=n=0
    for r,h in zip(R,H): r=r.split(); e+=S.edits(r,h.lower().split()); n+=len(r)
    return round(100*e/n,2)
lat=lambda H: round(100*sum(bool(re.search("[a-zA-Z]",w)) for h in H for w in h.split())/max(1,sum(len(h.split()) for h in H)),2)
dev=lambda H: round(100*sum(bool(re.search("[ऀ-ॿ]",w)) for h in H for w in h.split())/max(1,sum(len(h.split()) for h in H)),2)
res={}
d=[json.loads(l) for l in open("/home/rani_beat/dev_v2.json")]; H=run([x["audio_filepath"] for x in d]); res["dev_tel"]=wer_ne([x["text"] for x in d],H); nh=list(H)
B="/home/kriti/neptel02"; refs=json.load(open(B+"/rani-asr/benchmark/references.json"))["segments"]
H=run([B+"/neptel/v0.2/audio/"+s["seg"] for s in refs],8); res["neptel02"]=wer_ne([s["reference"] for s in refs],H); nh+=H
json.dump([{"seg":s["seg"],"text":h} for s,h in zip(refs,H)],open(p.replace(".nemo",".neptel02.json"),"w"),ensure_ascii=False,indent=0)
F="/home/rani_beat/fleurs"; seen=set(); it=[]
for r in csv.reader(open(F+"/data/ne_np/test.tsv"),delimiter="\t",quoting=csv.QUOTE_NONE):
    if r[1] in seen or not os.path.exists(F+"/test/"+r[1]): continue
    seen.add(r[1]); it.append((F+"/test/"+r[1],r[2]))
H=run([a for a,_ in it]); res["fleurs_ne"]=wer_ne([t for _,t in it],H); nh+=H
res["ne_latin%"]=lat(nh); eh=[]
for k,f in [("ls_clean_en","en_test_ls.json"),("fleurs_en","en_test_fleurs.json")]:
    if not os.path.exists(f"{O}/{f}"): continue
    d=[json.loads(l) for l in open(f"{O}/{f}")]; H=run([x["audio_filepath"] for x in d]); res[k]=wer_en([x["text"] for x in d],H); eh+=H
res["en_devanagari%"]=dev(eh)
# code-switched test: held-out English (LS test-clean, FLEURS en) spliced with held-out Nepali (dev)
def nrm(t):
    out=[]
    for w in re.sub(r"[^a-zA-Z'ऀ-ॿ ]+"," ",t).split():
        out+= [w.lower()] if re.search("[a-zA-Z]",w) else S.normalize(w).split()
    return out
d=[json.loads(l) for l in open(f"{O}/mix_test.json")]; H=run([x["audio_filepath"] for x in d]); e=n=0
for x,h in zip(d,H): r=nrm(x["text"]); e+=S.edits(r,nrm(h)); n+=len(r)
res["mix_wer"]=round(100*e/n,2)
line=tag+"\t"+"\t".join(f"{k} {v}" for k,v in res.items())
open(O+"/results_bi.tsv","a").write(line+"\n"); print(line,flush=True)
