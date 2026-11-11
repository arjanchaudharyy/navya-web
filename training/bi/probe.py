import json,sys,torch,soundfile as sf,nemo.collections.asr as na
m=na.models.ASRModel.restore_from(sys.argv[1],map_location="cuda").eval()
d=[json.loads(l) for l in open("/home/rani_beat/bi/mix_test.json")][:20]; bf=[]
for x in d:
  a,_=sf.read(x["audio_filepath"],dtype="float32"); t=torch.tensor(a)[None].cuda()
  with torch.no_grad(): lp,ln,_=m.forward(input_signal=t,input_signal_length=torch.tensor([t.shape[1]]).cuda())
  bf.append((lp.argmax(-1)[0]==lp.shape[-1]-1).float().mean().item())
print("PROBE",sys.argv[1].split("/")[-1],"blank_frac",round(sum(bf)/len(bf),4))
print("REF",d[0]["text"][:120]); print("HYP",m.transcribe([d[0]["audio_filepath"]])[0])
