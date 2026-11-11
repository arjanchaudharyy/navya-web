# CTC prefix beam search + token n-gram LM (KenLM), the same algorithm the browser will run.
import sys,pickle,math,numpy as np,kenlm,sentencepiece as spm
sys.path.insert(0,"/home/kriti/neptel02/rani-asr/eval"); import score_v02 as S
from multiprocessing import Pool
sp=spm.SentencePieceProcessor(model_file="/home/rani_beat/small/ne_tok/tokenizer.model")
D=pickle.load(open(sys.argv[1],"rb"))["sets"]; LM=None
def lse(a,b):
    if a==-1e30: return b
    if b==-1e30: return a
    m=max(a,b); return m+math.log1p(math.exp(-abs(a-b)))
def decode(lp,alpha,beta,W=8,K=12):
    blank=lp.shape[1]-1; lp=lp.astype(np.float32)
    # beam entry: prefix tuple -> [pb, pnb, lmscore, lmstate]
    st=kenlm.State(); 
    if LM: LM.NullContextWrite(st)
    beams={():[0.0,-1e30,0.0,st]}
    for t in range(lp.shape[0]):
        row=lp[t]; top=np.argpartition(-row,K)[:K]; nb={}
        def get(p,lm,s):
            if p not in nb: nb[p]=[-1e30,-1e30,lm,s]
            return nb[p]
        for p,(pb,pnb,lms,s) in beams.items():
            tot=lse(pb,pnb)
            e=get(p,lms,s); e[0]=lse(e[0],tot+row[blank])
            for c in top:
                c=int(c)
                if c==blank: continue
                pc=row[c]
                if p and p[-1]==c:
                    e=get(p,lms,s); e[1]=lse(e[1],pnb+pc)   # repeat collapses
                    np_=p+(c,); add=pb+pc
                else:
                    np_=p+(c,); add=tot+pc
                if np_ in nb: e=nb[np_]
                else:
                    if LM and alpha>0:
                        s2=kenlm.State(); l=LM.BaseScore(s,chr(c+100),s2)*math.log(10)
                    else: s2=s; l=0.0
                    e=get(np_,lms+alpha*l+beta,s2)
                e[1]=lse(e[1],add)
        beams=dict(sorted(nb.items(),key=lambda kv:-(lse(kv[1][0],kv[1][1])+kv[1][2]))[:W])
    best=max(beams.items(),key=lambda kv:lse(kv[1][0],kv[1][1])+kv[1][2])[0]
    return sp.decode(list(best))
def wer(R,H):
    e=n=0
    for r,h in zip(R,H): r=S.normalize(r).split(); e+=S.edits(r,S.normalize(h).split()); n+=len(r)
    return round(100*e/n,2)
def job(a):
    i,k,al,be=a; return decode(D[k][0][i],al,be)
def init(path):
    global LM; LM=kenlm.Model(path) if path!="none" else None
if __name__=="__main__":
    lmpath=sys.argv[2]; sets=sys.argv[3].split(","); grid=[tuple(map(float,g.split(":"))) for g in sys.argv[4].split(",")]
    with Pool(26,initializer=init,initargs=(lmpath,)) as P:
        for k in sets:
            for al,be in grid:
                H=P.map(job,[(i,k,al,be) for i in range(len(D[k][0]))],chunksize=4)
                print("LMRES",lmpath.split("/")[-1],k,"alpha",al,"beta",be,"WER",wer(D[k][1],H),flush=True)
