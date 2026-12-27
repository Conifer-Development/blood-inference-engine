# Greedy codes, first-frame logits and a prompt hidden row from the official model, float32.
import torch, json, sys, numpy as np, time
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(8)
m=Qwen3TTSModel.from_pretrained('/home/user/hf/tts',dtype=torch.float32,device_map='cpu',attn_implementation='eager')
T="Hello there. This is a test of the speech engine."
cap={}
t=m.model.talker
def hook(mod,args,kw,out):
    if 'first' not in cap:
        cap['first']=out.logits[0,-1].float().numpy(); cap['hidden']=out.past_hidden[0,0].float().numpy(); cap['n']=out.logits.shape[1]; cap['emb']=kw['inputs_embeds'][0].float().numpy()
t.register_forward_hook(hook,with_kwargs=True)
codes={}
orig=m.model.speech_tokenizer.decode
def dec(x,*a,**k):
    codes['c']=[c['audio_codes'].cpu().numpy() for c in x]; return orig(x,*a,**k)
m.model.speech_tokenizer.decode=dec
t0=time.time()
w,sr=m.generate_custom_voice(text=T,speaker='ryan',language='English',do_sample=False,subtalker_dosample=False,max_new_tokens=80)
c=codes['c'][0]
np.savez('/home/user/ref/tts_oracle.npz',codes=c,first=cap['first'],hidden=cap['hidden'],emb=cap['emb'],wav=w[0])
print('prompt',cap['n'],'frames',c.shape,'secs',len(w[0])/sr,'took',time.time()-t0)
print(json.dumps(c[:6].tolist())); print('top',np.argsort(-cap['first'])[:5].tolist(),np.sort(-cap['first'])[:5].tolist())
