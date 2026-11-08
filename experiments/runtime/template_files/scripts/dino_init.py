"""DINO v1 2D-pretrained transfer. Factory RNG and random 3D/head remain intact."""
import hashlib
import torch
from remcil.models.factory import build_initial_model

def file_sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def initialize(config, initialization, model_seed, head_seed, initial_classes=6):
 model=build_initial_model(config,initial_classes,model_seed,head_seed)
 if initialization['mode']=='scratch':return model,[]
 if initialization['mode']!='dino':raise ValueError('Only scratch or dino')
 asset=initialization['weight'];assert file_sha(asset['path'])==asset['sha256']
 src=torch.load(asset['path'],map_location='cpu',weights_only=True); dst=model.state_dict();mapped={};table=[];used=set()
 def add(t,s,v=None,rule='identity'):
  value=src[s] if v is None else v
  assert dst[t].shape==value.shape,(s,t,src[s].shape,value.shape,dst[t].shape)
  mapped[t]=value;used.add(s);table.append({'source':s,'target':t,'source_shape':list(src[s].shape),'target_shape':list(value.shape),'rule':rule})
 add('backbone.cls_token','cls_token')
 add('backbone.cls_pos_embed','pos_embed',src['pos_embed'][:,:1],'split CLS position, added once')
 add('tokenizer_2d.pos_embed','pos_embed',src['pos_embed'][:,1:],'split 196 patch positions, added once')
 # Fold loader x=(p-.5)/.25 -> RGB (p-mu)/sigma. Accumulate constants in float64, store FP32.
 w=src['patch_embed.proj.weight'].double();mu=torch.tensor([.485,.456,.406],dtype=torch.float64);sd=torch.tensor([.229,.224,.225],dtype=torch.float64)
 add('tokenizer_2d.proj.weight','patch_embed.proj.weight',(w*(.25/sd)[None,:,None,None]).sum(1,keepdim=True).float(),'sum_c 0.25/sigma_c W_c')
 add('tokenizer_2d.proj.bias','patch_embed.proj.bias',(src['patch_embed.proj.bias'].double()+(w*((.5-mu)/sd)[None,:,None,None]).sum((1,2,3))).float(),'b+sum_cuv ((0.5-mu_c)/sigma_c) W_cuv; also uses patch_embed.proj.weight')
 for i in range(12):
  for k in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','mlp.fc1.weight','mlp.fc1.bias','mlp.fc2.weight','mlp.fc2.bias']:
   add(f'backbone.blocks.{i}.{k}',f'blocks.{i}.{k}')
  for t,s in [('attn.in_proj_weight','attn.qkv.weight'),('attn.in_proj_bias','attn.qkv.bias'),('attn.out_proj.weight','attn.proj.weight'),('attn.out_proj.bias','attn.proj.bias')]:add(f'backbone.blocks.{i}.{t}',f'blocks.{i}.{s}',rule='Q,K,V order preserved' if 'qkv' in s else 'identity')
 for k in ['weight','bias']:add('backbone.norm.'+k,'norm.'+k)
 whitelist={k for k in dst if k.startswith(('head.','tokenizer_3d.'))}
 assert set(dst)-set(mapped)==whitelist
 assert set(src)==used,sorted(set(src)-used)
 dst.update(mapped);model.load_state_dict(dst,strict=True)
 return model,table
