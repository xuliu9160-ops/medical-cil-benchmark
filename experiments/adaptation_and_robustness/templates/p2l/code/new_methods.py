"""Isolated P2L author-aligned method definitions; runtime admission remains separate."""
import os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import copy, contextlib, hashlib, math, random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from remcil.models.config import ModelConfig, EncoderConfig, Tokenizer2DConfig, Tokenizer3DConfig
from remcil.models.model import REMCILModel
from remcil.training.config import SchedulerConfig
from remcil.training.scheduler import WarmupCosineScheduler

torch.set_num_threads(1)
COUNTS=(6,10,14,18)
METHODS=('AdaptFormer64','P2L_CA','L2P','MULTI_LANE')

def guard(mode='prepare', allow_training=False, allow_gpu=False, allow_real_data_eval=False):
    if mode not in ('prepare','status','test_cpu') or any((allow_training,allow_gpu,allow_real_data_eval)):
        raise PermissionError('Preparation only: new user execution instruction and a separately reviewed runtime are required')

@contextlib.contextmanager
def isolated_rng(seed):
    # CPU generator only. torch.manual_seed may consult CUDA; do not call it here.
    state=torch.get_rng_state()
    torch.set_rng_state(torch.Generator(device='cpu').manual_seed(int(seed)).get_state())
    try: yield
    finally: torch.set_rng_state(state)

def model_config(tiny=False,seed=2027):
    d=24 if tiny else 768
    return ModelConfig(encoder=EncoderConfig(embed_dim=d,depth=12,num_heads=3 if tiny else 12,layer_norm_eps=1e-6),
        tokenizer_2d=Tokenizer2DConfig(image_size=8 if tiny else 224,patch_size=4 if tiny else 16,in_channels=1,embed_dim=d),
        tokenizer_3d=Tokenizer3DConfig(volume_size=12 if tiny else 112,patch_size=4 if tiny else 16,in_channels=1,embed_dim=d),head_init_seed=seed)

def build_encoder(config,seed):
    with isolated_rng(seed): m=REMCILModel(config,6)
    m.head=nn.Identity()
    return m

def tokens(encoder,x):
    p=encoder._route(x)
    return torch.cat([(encoder.backbone.cls_token+encoder.backbone.cls_pos_embed).expand(x.shape[0],-1,-1),p],1)

def attention(block,x):
    z=block.norm1(x)
    return x+block.attn(z,z,z,need_weights=False)[0]

class Bottleneck(nn.Module):
    def __init__(self,d,width=64,scale=1.,dropout=0.,zero_up=True):
        super().__init__();self.down=nn.Linear(d,width);self.up=nn.Linear(width,d)
        self.scale=scale;self.dropout=dropout
        nn.init.kaiming_normal_(self.down.weight,mode="fan_in",nonlinearity="relu")
        nn.init.zeros_(self.down.bias)
        if zero_up: nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    def forward(self,x):
        return self.scale*self.up(F.dropout(F.relu(self.down(x)),self.dropout,self.training))

class AuthorAlignedCA(nn.Module):
    """P2L author Adapter(lora, scale=.1, dropout=.1, no LN, add_residual=False)."""
    def __init__(self,d,width=64):
        super().__init__();self.down=nn.Linear(d,width);self.up=nn.Linear(width,d)
        self.scale=.1;self.dropout=.1
        nn.init.kaiming_uniform_(self.down.weight,a=math.sqrt(5))
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.down.bias);nn.init.zeros_(self.up.bias)
    def forward(self,x):
        return self.scale*self.up(F.dropout(F.relu(self.down(x)),self.dropout,self.training))

def p2l_block(block,x,ca=None):
    # Frozen medical DINO block has no stochastic depth and zero backbone dropout.
    # Attention/MLP retain their original modules; CA receives raw post-attention a.
    a=attention(block,x)
    adapt=ca(a) if ca is not None else 0.
    return a+(block.mlp(block.norm2(a))+adapt)

class ClassHeads(nn.Module):
    """Separate parameter objects make old-row freezing real (also under weight decay)."""
    def __init__(self,d,seed,kind):
        super().__init__();self.rows=nn.ModuleList();self.d=d;self.seed=seed;self.kind=kind
    def expand(self,n):
        for i in range(len(self.rows),n):
            with isolated_rng(self.seed*1000003+i):
                h=nn.Linear(self.d,1)
                if self.kind=='benchmark':
                    g=torch.Generator().manual_seed(self.seed*1000003+i)
                    with torch.no_grad():
                        h.weight.copy_(torch.randn((1,self.d),generator=g)*.02)
                        h.bias.copy_(torch.randn((1,),generator=g)*.02)
                elif self.kind=='l2p': nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
                elif self.kind=='multi_lane': nn.init.trunc_normal_(h.weight,std=.02);nn.init.zeros_(h.bias)
            self.rows.append(h)
    def forward(self,x):
        return torch.cat([h(x if x.ndim==2 else x[:,i]) for i,h in enumerate(self.rows)],-1)

class PreparedMethod(nn.Module):
    def __init__(self,encoder,method,seed=2027,counts=COUNTS):
        super().__init__();assert method in METHODS
        self.encoder=encoder;self.method=method;self.seed=seed;self.stage=-1;self.seen=0;self.counts=tuple(counts)
        self.d=encoder.config.encoder.embed_dim
        self.module_seed=seed*1000003+732451
        self.adapters=nn.ModuleDict();self.class_prompts=nn.ParameterList();self.paths=nn.ModuleList()
        self.heads=ClassHeads(self.d,seed,'l2p' if method=='L2P' else ('p2l' if method=='P2L_CA' else 'benchmark'))
        with isolated_rng(self.module_seed):
            if method=='AdaptFormer64':
                self.adapters=nn.ModuleDict({str(i):Bottleneck(self.d,64,.1,.1) for i in range(12)})
            elif method=='P2L_CA':
                self.adapters=nn.ModuleDict({str(i):AuthorAlignedCA(self.d,64) for i in range(3,12)})
            elif method=='L2P':
                self.pool=nn.Parameter(torch.empty(10,10,self.d).uniform_(0.,.01))
                self.keys=nn.Parameter(torch.empty(10,self.d).uniform_(0.,.01))
        self.encoder.requires_grad_(False)
    def start_stage(self,stage):
        if stage!=self.stage+1 or stage>=len(self.counts):raise ValueError('stages must advance T0,T1,T2,T3 exactly once')
        old=self.seen;n=self.counts[stage]
        with isolated_rng(self.module_seed+stage+1):
            if self.method=='MULTI_LANE':
                path=Lane(self.d,self.encoder.config.encoder.num_heads,n-old,self.seed,stage,len(self.counts))
                if stage:
                    with torch.no_grad():
                        path.selectors.copy_(self.paths[-1].selectors)
                        for new,prev in zip(path.prefix,self.paths[-1].prefix):new.copy_(prev)
                self.paths.append(path)
            else:
                self.heads.expand(n)
                if self.method=='P2L_CA':
                    for _ in range(old,n):self.class_prompts.append(nn.Parameter(torch.randn(self.d)*.02))
        self.requires_grad_(False)
        if self.method=='MULTI_LANE':self.paths[-1].requires_grad_(True)
        else:
            for h in self.heads.rows[old:]:h.requires_grad_(True)
            if self.method=='AdaptFormer64' or (self.method=='P2L_CA' and stage==0):self.adapters.requires_grad_(True)
            if self.method=='P2L_CA':
                for p in self.class_prompts[old:]:p.requires_grad_(True)
            if self.method=='L2P':self.pool.requires_grad_(True);self.keys.requires_grad_(True)
        # Remove stale gradients explicitly as well as removing frozen params from optimizer.
        for p in self.parameters():p.grad=None
        self.stage=stage;self.seen=n
    def classifier_parameters(self):
        modules=[p.head for p in self.paths] if self.method=='MULTI_LANE' else [self.heads]
        return [p for m in modules for p in m.parameters()]
    def train(self,mode=True):
        super().train(mode);self.encoder.eval();return self
    def query(self,x):
        with torch.no_grad():return self.encoder.forward_features(x)
    def retrieve(self,q):
        # Official l2_normalize clamps squared norm at 1e-12 (not norm at 1e-12).
        norm=lambda v:v*torch.rsqrt((v*v).sum(-1,keepdim=True).clamp_min(1e-12))
        q=norm(q.detach());k=norm(self.keys);sim=q@k.T
        per_sample=torch.argsort(sim,dim=-1,descending=True,stable=True)[:,:4]
        ids,counts=torch.unique(per_sample,sorted=True,return_counts=True)
        chosen=ids[torch.argsort(counts,descending=True,stable=True)[:4]]
        pull=(q[:,None,:]*k[chosen][None,:,:]).sum()/q.shape[0]
        return chosen,pull,per_sample
    def prompted(self,x,ids):
        z=tokens(self.encoder,x)
        prompt=self.pool[ids].reshape(1,-1,self.d).expand(x.shape[0],-1,-1)
        z=torch.cat([prompt,z],1)
        for b in self.encoder.backbone.blocks:z=b(z)
        return self.heads(self.encoder.backbone.norm(z)[:,:40].mean(1))
    def logical_forward(self,cxr,ct):
        if self.method=='L2P':
            q=torch.cat([self.query(cxr),self.query(ct)],0)
            ids,pull,_=self.retrieve(q)
            return self.prompted(cxr,ids),self.prompted(ct,ids),{'pull':pull,'ids':ids,'N':len(q)}
        return self(cxr),self(ct),{}
    def patch_stream(self,x):
        with torch.no_grad():
            z=tokens(self.encoder,x);stream=[]
            for b in self.encoder.backbone.blocks:stream.append(b.norm1(z));z=b(z)
        return stream
    def forward(self,x):
        if self.stage<0:raise RuntimeError('call stage lifecycle first')
        if self.method=='L2P':
            ids,_,_=self.retrieve(self.query(x));return self.prompted(x,ids)
        if self.method=='MULTI_LANE':
            stream=self.patch_stream(x)
            # Train only the current path; evaluation always concatenates all learned paths.
            if self.training:
                out=self.paths[-1](self.encoder,stream)
                return torch.cat([out.new_zeros(len(x),self.seen-out.shape[1]),out],-1)
            return torch.cat([p(self.encoder,stream) for p in self.paths],-1)
        z=tokens(self.encoder,x)
        for i,b in enumerate(self.encoder.backbone.blocks):
            if self.method=='P2L_CA' and i==6:
                p=torch.stack(list(self.class_prompts))[None].expand(x.shape[0],-1,-1)
                z=torch.cat([p,z],1)
            if self.method=='P2L_CA':
                z=p2l_block(b,z,self.adapters[str(i)] if str(i) in self.adapters else None)
                continue
            a=attention(b,z);v=b.norm2(a)
            branch=0.
            if str(i) in self.adapters:
                # AdaptFormer branch; P2L is handled above by author-aligned p2l_block.
                branch=self.adapters[str(i)](a if self.method=='AdaptFormer64' else v)
            z=a+b.mlp(v)+branch
        z=self.encoder.backbone.norm(z)
        return self.heads(z[:,:self.seen] if self.method=='P2L_CA' else z[:,0])
    def current_path_forward(self,x):
        if self.method!='MULTI_LANE':return self(x)
        return self.paths[-1](self.encoder,self.patch_stream(x))
    def get_extra_state(self):return {'schema_version':1,'method':self.method,'seed':self.seed,'module_seed':self.module_seed,'stage':self.stage,'seen':self.seen,**({'ca_author_commit':'eb848581b556bb900297ec87e772158293c8d6e3','counts':self.counts} if self.method=='P2L_CA' else {})}
    def set_extra_state(self,s):
        if s!=self.get_extra_state():raise ValueError('rebuild identical method/stages before strict state restore')

class Lane(nn.Module):
    def __init__(self,d,heads,classes,seed,stage,stages=4):
        super().__init__();self.heads=heads
        # Official orthogonal initialization operates over the entire task bank flattened from dim1.
        sel=torch.empty(stages,20,d);nn.init.orthogonal_(sel)
        self.selectors=nn.Parameter(sel[0].clone())
        self.prefix=nn.ParameterList()
        for _ in range(5):
            p=torch.empty(2,stages,20,heads,d//heads);nn.init.orthogonal_(p)
            self.prefix.append(nn.Parameter(p[:,0].clone()))
        self.head=nn.Linear(d,classes);nn.init.trunc_normal_(self.head.weight,std=.02);nn.init.zeros_(self.head.bias)
    def forward(self,encoder,stream):
        B=stream[0].shape[0];d=self.selectors.shape[-1]
        z=torch.cat([encoder.backbone.cls_token.expand(B,-1,-1),self.selectors[None].expand(B,-1,-1)],1)
        for i,(b,patch) in enumerate(zip(encoder.backbone.blocks,stream)):
            u=b.norm1(z);selectors=u[:,1:]
            summarized=torch.softmax(selectors@patch.transpose(-1,-2)/math.sqrt(d),-1)@patch
            task=torch.cat([u[:,:1],summarized],1)
            out=prefix_attention(b.attn,task,self.prefix[i] if i<5 else None)
            # Drop summarized outputs; restore normalized selectors before residual+MLP.
            z=z+torch.cat([out[:,:1],selectors],1)
            z=z+b.mlp(b.norm2(z))
        cls=encoder.backbone.norm(z)[:,0]
        return self.head(F.normalize(cls,dim=-1)) # temperature exactly 1

def prefix_attention(attn,x,prefix=None):
    B,N,D=x.shape;H=attn.num_heads;hd=D//H
    q,k,v=F.linear(x,attn.in_proj_weight,attn.in_proj_bias).reshape(B,N,3,H,hd).permute(2,0,3,1,4)
    if prefix is not None:
        k=torch.cat([prefix[0].permute(1,0,2)[None].expand(B,-1,-1,-1),k],-2)
        v=torch.cat([prefix[1].permute(1,0,2)[None].expand(B,-1,-1,-1),v],-2)
    y=(torch.softmax(q@k.transpose(-1,-2)/math.sqrt(hd),-1)@v).transpose(1,2).reshape(B,N,D)
    return F.linear(y,attn.out_proj.weight,attn.out_proj.bias)

def asl_elements(logits,y,gamma_pos=0.,gamma_neg=4.,clip=.05,detach_focal=True):
    p=logits.sigmoid();neg=(1-p+clip).clamp(max=1)
    logp=y*p.clamp_min(1e-8).log()+(1-y)*neg.clamp_min(1e-8).log()
    weight=(1-(p*y+neg*(1-y))).pow(gamma_pos*y+gamma_neg*(1-y))
    if detach_focal:weight=weight.detach()
    return -weight*logp

def source_loss(logits,target,source_valid_label_mask,observedness,current_legal,kind='bce'):
    mask=(source_valid_label_mask.bool()&observedness.bool()&current_legal.bool()).expand_as(logits)
    # Sanitize unobserved targets BEFORE applying pointwise losses (unknown may be NaN/-1).
    y=torch.where(mask,target,torch.zeros_like(target))
    legal=y[mask]
    if legal.numel() and not ((legal>=0)&(legal<=1)&torch.isfinite(legal)).all():raise ValueError('invalid supervised target')
    elem=asl_elements(logits,y) if kind=='asl' else F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    return torch.where(mask,elem,torch.zeros_like(elem)).sum()/mask.sum().clamp_min(1)

def dual_loss(cxr,ct,kind='bce',pull=None):
    loss=.5*source_loss(*cxr,kind=kind)+.5*source_loss(*ct,kind=kind)
    return loss if pull is None else loss-pull

class NoUpdateAdamW(torch.optim.AdamW):
    def step(self,*args,**kwargs):raise PermissionError('optimizer updates forbidden in preparation')

def parameter_groups(model):
    heads={id(p) for p in model.classifier_parameters()}
    groups=[{'params':[],'weight_decay':.05,'lr':1e-4},{'params':[],'weight_decay':0.,'lr':1e-4}]
    names=[[],[]];seen=set()
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if id(p) in seen:raise ValueError('duplicate')
        seen.add(id(p));idx=int(id(p) in heads);groups[idx]['params'].append(p);names[idx].append(name)
    if seen!={id(p) for p in model.parameters() if p.requires_grad}:raise ValueError('incomplete trainable coverage')
    return [g for g in groups if g['params']], [{'weight_decay':g['weight_decay'],'lr':g['lr'],'names':n} for g,n in zip(groups,names) if n]

def prepare_stage(model,stage,total_steps):
    model.start_stage(stage) # structure -> whitelist/freeze -> optimizer -> scheduler
    if hasattr(model,'method_adapter'):
        from types import SimpleNamespace
        model.method_adapter.on_stage_start(SimpleNamespace(stage=f'T{stage}',device=torch.device('cpu')))
    groups,names=parameter_groups(model)
    opt=NoUpdateAdamW(groups,lr=1e-4,betas=(.9,.999),eps=1e-8)
    sched=WarmupCosineScheduler(opt,SchedulerConfig(total_steps=total_steps,warmup_steps=int(total_steps*.1),min_lr_ratio=.1))
    return opt,sched,names

def encoder_subset(state):
    return {k:v for k,v in state.items() if k.startswith(('tokenizer_2d.','tokenizer_3d.','backbone.'))}

def load_common_encoder(encoder,checkpoint,expected_seed,expected_file_hash):
    h=hashlib.sha256()
    with open(checkpoint,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    if h.hexdigest()!=expected_file_hash:raise ValueError('asset file hash mismatch')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    if (cp['current_stage'],cp['epoch'],cp['global_step'],cp['model_init_seed'])!=('T0',10,9050,expected_seed):raise ValueError('not a same-seed complete T0')
    state=encoder_subset(cp['model_state_dict']);encoder.load_state_dict(state,strict=True)
    return state # Never import head/optimizer/scheduler/MAS state.

def capture_rng():return {'torch_cpu':torch.get_rng_state(),'numpy':np.random.get_state(),'python':random.getstate()}
def restore_rng(s):torch.set_rng_state(s['torch_cpu']);np.random.set_state(s['numpy']);random.setstate(s['python'])

class MatchedReference(nn.Module):
    """Configuration/integration adapter around the frozen project's FT/MAS implementations."""
    def __init__(self,config,method,seed):
        super().__init__()
        from remcil.methods.vanilla import Vanilla
        from remcil.methods.mas import MAS,MASConfig
        if method not in ('FT_matched','MAS_matched_lambda1'):raise ValueError(method)
        with isolated_rng(seed):self.model=REMCILModel(config,6)
        self.method_adapter=Vanilla() if method=='FT_matched' else MAS(MASConfig(lambda_mas=1.))
        self.stage=-1
    def start_stage(self,stage):
        if stage!=self.stage+1:raise ValueError('invalid stage')
        with isolated_rng(self.model.config.head_init_seed*1000003+stage):self.model.expand_head(COUNTS[stage])
        self.model.requires_grad_(True)
        self.stage=stage
        # MAS on_stage_start must be called by future runner with real ctx before optimizer;
        # no omega estimation or real-data context is created during preparation.
    def classifier_parameters(self):return list(self.model.head.parameters())
    def forward(self,x):return self.model(x)
    def initialize_encoder_subset(self,state):
        missing,unexpected=self.model.load_state_dict(encoder_subset(state),strict=False)
        if set(missing)!={'head.linear.weight','head.linear.bias'} or unexpected:raise ValueError('invalid encoder subset')
        if hasattr(self.method_adapter,'state') and len(self.method_adapter.state):raise ValueError('MAS must begin empty')
