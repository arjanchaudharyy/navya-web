# One SentencePiece vocabulary for Nepali (Devanagari) + English (Latin), balanced text sample.
import json,random,os,sentencepiece as spm
random.seed(0); O="/home/rani_beat/bi"
ne=[json.loads(l)["text"] for f in ["/home/rani_beat/kd/train_kd.json",O+"/ne_fleurs_train.json"] for l in open(f)]
en=[json.loads(l)["text"] for l in open(O+"/en_train.json")]
random.shuffle(ne); random.shuffle(en); N=min(150000,len(ne),len(en))
os.makedirs(O+"/tok",exist_ok=True); open(O+"/tok/text.txt","w").write("\n".join(ne[:N]+en[:N])+"\n")
spm.SentencePieceTrainer.train(input=O+"/tok/text.txt",model_prefix=O+"/tok/tokenizer",vocab_size=int(os.environ.get("V",512)),model_type="unigram",character_coverage=1.0,input_sentence_size=2*N,shuffle_input_sentence=True,bos_id=-1,eos_id=-1,unk_id=0)
sp=spm.SentencePieceProcessor(model_file=O+"/tok/tokenizer.model")
open(O+"/tok/vocab.txt","w").write("\n".join(sp.id_to_piece(i) for i in range(sp.get_piece_size()))+"\n")
for s in ["मेरो सिम कार्डमा इन्टरनेट चलेन","my internet is not working today"]: print(s,"->",sp.encode(s,out_type=str))
print("TOKDONE",sp.get_piece_size(),"lines",2*N,flush=True)
