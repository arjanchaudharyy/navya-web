# dump CTC log-probs of a model on dev(300), NepTel(78), FLEURS ne(726) for LM decoding experiments
import os,sys,json,csv,torch,numpy as np,soundfile as sf,warnings; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
import nemo.collections.asr as na
m=na.models.ASRModel.restore_from(sys.argv[1],map_location="cuda").eval(); out=sys.argv[2]
sets={}
d=[json.loads(l) for l in open("/home/rani_beat/dev_v2.json")][:300]; sets["dev"]=[(x["audio_filepath"],x["text"]) for x in d]
B="/home/kriti/neptel02"; refs=json.load(open(B+"/rani-asr/benchmark/references.json"))["segments"]; sets["neptel"]=[(B+"/neptel/v0.2/audio/"+s["seg"],s["reference"]) for s in refs]
F="/home/rani_beat/fleurs"; seen=set(); it=[]
for r in csv.reader(open(F+"/data/ne_np/test.tsv"),delimiter="\t",quoting=csv.QUOTE_NONE):
    if r[1] in seen or not os.path.exists(F+"/test/"+r[1]): continue
    seen.add(r[1]); it.append((F+"/test/"+r[1],r[2]))
sets["fleurs"]=it
res={}
for k,items in sets.items():
    L=[]
    for f,t in items:
        a,sr=sf.read(f,dtype="float32",always_2d=True); a=a.mean(1)
        if sr!=16000:
            import librosa; a=librosa.resample(a,orig_sr=sr,target_sr=16000)
        x=torch.tensor(a)[None].cuda()
        with torch.no_grad(): lp,ln,_=m.forward(input_signal=x,input_signal_length=torch.tensor([x.shape[1]]).cuda())
        L.append(lp[0,:ln[0]].float().cpu().numpy().astype(np.float16))
    res[k]=(L,[t for _,t in items])
import pickle; pickle.dump({"vocab":m.tokenizer.vocab if hasattr(m.tokenizer,"vocab") else None,"sets":res},open(out,"wb"))
print("DUMPED",{k:len(v[0]) for k,v in res.items()})
