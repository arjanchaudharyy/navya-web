# Bilingual Navya (Nepali + English): FastConformer-CTC, continued from the from-scratch checkpoint on Kriti teacher labels on Kriti's 256-piece Nepali vocabulary.
import os,sys,json,math,tarfile,yaml,shutil,warnings; warnings.filterwarnings("ignore"); os.environ["HOME"]="/home"
import torch; torch.set_float32_matmul_precision("high"); torch.backends.cudnn.allow_tf32=True
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from omegaconf import OmegaConf
import nemo.collections.asr as na
D,L,H,TAG,EPOCHS=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5])
TRAIN=os.environ.get("TRAIN","/home/rani_beat/train_v4.json"); OUTD=os.environ.get("OUTD","/home/rani_beat/small"); os.makedirs(OUTD,exist_ok=True)
tok=os.environ.get("TOK",f"{OUTD}/ne_tok")
if not os.path.exists(tok+"/tokenizer.model"):
    t="/tmp/ktx"; os.makedirs(t,exist_ok=True); tarfile.open("/home/kriti/kriti_telephony/kriti_telephony.nemo").extractall(t)
    c=yaml.safe_load(open(t+"/model_config.yaml"))["tokenizer"]["langs"]["ne"]; os.makedirs(tok,exist_ok=True)
    shutil.copy(t+"/"+c["model_path"][5:],tok+"/tokenizer.model"); shutil.copy(t+"/"+c["vocab_path"][5:],tok+"/vocab.txt"); shutil.copy(t+"/"+c["spe_tokenizer_vocab"][5:],tok+"/tokenizer.vocab")
BS=int(os.environ.get("BS","64")); n=sum(1 for f in TRAIN.split(",") for _ in open(f)); ACC=int(os.environ.get("ACC","1")); steps=math.ceil(n/BS/ACC)*EPOCHS
ds=lambda mf,sh: {"manifest_filepath":mf,"sample_rate":16000,"batch_size":BS,"shuffle":sh,"num_workers":24,"pin_memory":True,"max_duration":20,"min_duration":0.3,"use_start_end_token":False}
cfg={"sample_rate":16000,"log_prediction":False,"ctc_reduction":"mean_volume","skip_nan_grad":False,
 "train_ds":ds(TRAIN,True),"validation_ds":ds("/home/rani_beat/dev_v2.json",False),
 "tokenizer":{"dir":tok,"type":"bpe"},
 "preprocessor":{"_target_":"nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor","sample_rate":16000,"normalize":"per_feature","window_size":0.025,"window_stride":0.01,"window":"hann","features":80,"n_fft":512,"log":True,"frame_splicing":1,"dither":1e-5,"pad_to":0,"pad_value":0.0},
 "spec_augment":{"_target_":"nemo.collections.asr.modules.SpectrogramAugmentation","freq_masks":2,"time_masks":10,"freq_width":27,"time_width":0.05},
 "encoder":{"_target_":"nemo.collections.asr.modules.ConformerEncoder","feat_in":80,"feat_out":-1,"n_layers":L,"d_model":D,"subsampling":"dw_striding","subsampling_factor":4,"subsampling_conv_channels":D,"causal_downsampling":False,"ff_expansion_factor":4,"self_attention_model":"rel_pos","n_heads":H,"att_context_size":[-1,-1],"xscaling":True,"untie_biases":True,"pos_emb_max_len":5000,"conv_kernel_size":9,"conv_norm_type":"batch_norm","dropout":0.1,"dropout_pre_encoder":0.1,"dropout_emb":0.0,"dropout_att":0.1},
 "decoder":{"_target_":"nemo.collections.asr.modules.ConvASRDecoder","feat_in":None,"num_classes":-1,"vocabulary":[]},
 "optim":{"name":"adamw","lr":float(os.environ.get("LR","2e-3")),"betas":[0.9,0.98],"weight_decay":1e-3,"sched":{"name":"CosineAnnealing","warmup_steps":int(os.environ.get("WARM","3000")),"min_lr":1e-5,"max_steps":steps}}}
m=na.models.EncDecCTCModelBPE(cfg=OmegaConf.create(cfg))
if os.environ.get("INIT"):
    src=na.models.EncDecCTCModelBPE.restore_from(os.environ["INIT"],map_location="cpu"); sd={k:v for k,v in src.state_dict().items() if not k.startswith("decoder.")}; print("INIT_FROM (encoder only)",os.environ["INIT"],m.load_state_dict(sd,strict=False),flush=True); del src
print("PARAMS",TAG,sum(p.numel() for p in m.parameters()),"steps",steps,flush=True)
if os.environ.get("COUNT_ONLY"): sys.exit(0)
class Save(Callback):
    def on_train_batch_end(self,tr,pm,o,b,i):
        if tr.current_epoch==0 and i in (2500,5000,7500): p=f"{OUTD}/{TAG}_probe{i}.nemo"; pm.save_to(p); print("PROBE_SAVED",p,flush=True)
    def on_train_epoch_end(self,tr,pm):
        p=f"{OUTD}/{TAG}_e{tr.current_epoch}.nemo"; pm.save_to(p); print("CKPT_SAVED",p,flush=True)
tr=pl.Trainer(devices=1,accelerator="gpu",max_epochs=EPOCHS,precision=os.environ.get("PREC","32-true"),enable_checkpointing=False,logger=False,gradient_clip_val=1.0,accumulate_grad_batches=ACC,log_every_n_steps=200,val_check_interval=1.0,callbacks=[Save()])
m.set_trainer(tr); m.setup_optimization(OmegaConf.create(cfg["optim"]))
tr.fit(m); m.save_to(f"{OUTD}/{TAG}.nemo"); print("TRAIN_DONE",flush=True)
