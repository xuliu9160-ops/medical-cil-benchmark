from common import *
import platform,ast
start=time.monotonic();assert not (OUTPUT_ROOT/'freeze.json').exists(),'Existing immutable freeze; do not overwrite'
required={'freeze.json':'6b24ccee330ab19a4a36810fae6f1038864c7f06875834808617ede5d01aac43','outputs/heads/dino/head_selection.json':'5783cc4949575935ac043224a78020217cc8b4ea07b07287febcb72df68b8d14','outputs/features/dino/features.npy':'bf6e690542387f8ae192085aaa171a6e4305bb41e03307cf2f431941774f52ba'}
hashes={};hash_start=time.monotonic()
for name,h in required.items():hashes[name]=sha(SOURCE_ROOT/name);assert hashes[name]==h,(name,hashes[name],h)
source_freeze=read(SOURCE_ROOT/'freeze.json');assert source_freeze['introduced']==INTRO and source_freeze['shared']==SHARED
assert source_freeze['checkpoints']['dino']['encoder_sha256']=='ec4025ccfb9c3fcad8dcd6a8e4d9fe6bc75d9ab746bfc288bbca79fd3883d3d2'
selection=read(SOURCE_ROOT/'outputs/heads/dino/head_selection.json');assert selection['chosen']['B']['lambda_value']==1.
assert read(SOURCE_ROOT/'outputs/features/dino/complete.json')['key']=='57123a8645b493024fce84a615cc6df8140504ac168af463dc4ff80763ae2696'
inventory={x['path']:x for x in read(SOURCE_ROOT/'outputs/private_inventory.json')};summary=[]
for stage in STAGES:
 n=sum(len(INTRO[s]) for s in STAGES[:STAGES.index(stage)+1])
 for source in SOURCES:
  for split in ['train','dev']:
   name=f'outputs/labels/{stage}_{source}_{split}.npz';h=sha(SOURCE_ROOT/name);assert h==source_freeze['labels'][name]==inventory[name]['sha256'];hashes[name]=h
   lab=labels(stage,source,split);assert set(lab.files)=={'idx','y','mask'};assert lab['y'].shape==lab['mask'].shape==(len(lab['idx']),18);assert lab['mask'].dtype==bool;assert np.all((lab['y'][lab['mask']]==0)|(lab['y'][lab['mask']]==1));assert len(set(lab['idx']))==len(lab['idx']);assert lab['idx'].min()>=0 and lab['idx'].max()<88083
   if split=='train':assert not lab['mask'][:,[c for c in range(18) if c not in INTRO[stage]]].any()
   else:assert not lab['mask'][:,n:].any()
   summary.append(dict(stage=stage,source=source,split=split,count=len(lab['idx']),mask_sha256=arrhash(lab['mask']),positive=(lab['y']*lab['mask']).sum(0).astype(int).tolist(),negative=((1-lab['y'])*lab['mask']).sum(0).astype(int).tolist()))
 for m in ['B','R','S']:
  for suffix in ['head.npz','compact.npz','metrics.json']:
   name=f'outputs/heads/dino/{stage}_{m}_{suffix}';hashes[name]=sha(SOURCE_ROOT/name);assert hashes[name]==inventory[name]['sha256']
  theta=np.load(SOURCE_ROOT/f'outputs/heads/dino/{stage}_{m}_head.npz')['theta'];assert theta.shape==((2,n,769) if m=='S' else (n,769));assert theta.dtype==np.float64 and np.isfinite(theta).all()
 name=f'outputs/heads/dino/{stage}_B_L2_dev.npz';hashes[name]=sha(SOURCE_ROOT/name);assert hashes[name]==inventory[name]['sha256']
for rel in ['outputs/features/dino/complete.json','outputs/features/dino/identity.json','outputs/heads/dino/costs.json','outputs/heads/dino/fit_diagnostics.json','outputs/summary/costs.json','outputs/summary/six_settings.json','audit.json','completion.json']:
 hashes[rel]=sha(SOURCE_ROOT/rel)
hash_seconds=time.monotonic()-hash_start
X=features();finite_start=time.monotonic()
for offset in range(0,len(X),4096):assert np.isfinite(X[offset:offset+4096]).all()
finite_seconds=time.monotonic()-finite_start
# Same identity/mask across time, with train/dev disjoint in shared index space.
for source in SOURCES:
 train_sets=[set(labels(s,source,'train')['idx']) for s in STAGES];dev0=labels('T0',source,'dev')
 assert not set.union(*train_sets)&set(dev0['idx'])
 for i,s in enumerate(STAGES):
  lab=labels(s,source,'dev');assert np.array_equal(lab['idx'],dev0['idx'])
  for later in STAGES[i+1:]:
   nextlab=labels(later,source,'dev');n=sum(len(INTRO[x]) for x in STAGES[:i+1]);assert np.array_equal(lab['y'][:,:n],nextlab['y'][:,:n]);assert np.array_equal(lab['mask'][:,:n],nextlab['mask'][:,:n])
# Baseline only; no new D-BS fitting or dev scores exist yet.
baseline=[];bstart=time.monotonic()
for stage in STAGES:
 theta=np.load(SOURCE_ROOT/f'outputs/heads/dino/{stage}_B_head.npz')['theta'];m,sc=evaluate(theta,X,stage);old=read(SOURCE_ROOT/f'outputs/heads/dino/{stage}_B_metrics.json');delta=verify_metrics(m,old)
 oldsc=np.load(SOURCE_ROOT/f'outputs/heads/dino/{stage}_B_L2_dev.npz');err={}
 for s in SOURCES:assert np.allclose(sc[s],oldsc[s],atol=1e-12,rtol=1e-12);err[s]=float(np.max(np.abs(sc[s]-oldsc[s])))
 baseline.append(dict(stage=stage,max_metric_difference=delta,score_max_abs=err,passed=True));print('BASELINE_PASS',stage,err,flush=True)
baseline_seconds=time.monotonic()-bstart
# Objective identity with unequal masks/M_s/q_sc; no optimizer used in technical checks.
g=np.random.default_rng(2027);theta=torch.from_numpy(g.normal(size=6));parts=[];unknown_checks=[]
for n,M in [(11,34),(7,21)]:
 h=g.normal(size=(n,5));y=(g.random(n)>.45).astype(float);mask=g.random(n)>.25;a=.5/M;q=a*int(mask.sum());z,yy,w=row_data(h,y,mask,a,q);changed=y.copy();changed[~mask]=999;z2,yy2,w2=row_data(h,changed,mask,a,q);assert torch.equal(z,z2) and torch.equal(yy,yy2) and torch.equal(w,w2)
 loss=(w*(torch.nn.functional.softplus(z@theta)-yy*(z@theta))).sum()+theta[:-1].square().sum();parts.append((z,yy,a,q,loss));unknown_checks.append(True)
qc=sum(x[3] for x in parts);constrained=sum(x[3]/qc*x[4] for x in parts);shared=sum(x[2]/qc*(torch.nn.functional.softplus(x[0]@theta)-x[1]*(x[0]@theta)).sum() for x in parts)+theta[:-1].square().sum();assert torch.allclose(constrained,shared,atol=1e-12,rtol=1e-12)
# Exact accepted solver function identity.
def getfn(p):return ast.get_source_segment(p.read_text(),next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='bce_fit'))
assert getfn(OUTPUT_ROOT/'code/bce_solver.py')==getfn(SOURCE_ROOT/'scripts/heads.py')
write(OUTPUT_ROOT/'evidence/baseline_checks.json',baseline);write(OUTPUT_ROOT/'evidence/label_audit.json',summary);write(OUTPUT_ROOT/'evidence/semantic_checks.json',dict(passed=True,unknown_mask_ignored=all(unknown_checks),weighted_source_objective_error=float(abs(constrained-shared)),bce_fit_identical=True,technical_optimizer_fits=0))
freeze=dict(utc=utc(),source_root=str(SOURCE_ROOT),output_root=str(OUTPUT_ROOT),new_settings=['D-BS'],reference_settings=['D-B','D-R','D-RS'],reference_RS_alias='prior S',prior_dev_results_already_seen=True,purpose='single attribution follow-up based on known prior dev; not independent blind confirmation',source_asset_sha256=hashes,encoder_sha256=source_freeze['checkpoints']['dino']['encoder_sha256'],feature_cache_key=read(SOURCE_ROOT/'outputs/features/dino/identity.json')['key'],feature_shape=[88083,768],feature_access='read-only mmap, original CLS, no new transforms or statistics',introduced=INTRO,shared=SHARED,classes=CLASS_NAMES,fit_rows=[dict(stage=s,class_id=c,source=source) for s in STAGES for c in INTRO[s] if c in SHARED for source in SOURCES],new_vector_count=10,lambda_value=1.,seed=2027,objective='M_s=sum mask over current new J; a=.5*m/M_s; q_sc=sum a; per source row sum(a/q_sc)*BCE+1*||w||^2; bias unpenalized; constrained objectives combine with q_sc/q_c',optimizer=dict(name='exact prior bce_fit, L-BFGS strong_wolfe',dtype='float64',zero_initialization=True,history_size=100,initial_iterations=300,additional_iterations_max=300,grad_inf_tolerance=1e-5),CT_only='copy same-stage D-B rows byte-exact; never future stage or ridge',old_rows='freeze weights and bias after introduction',threads=4,device='CPU only; CUDA_VISIBLE_DEVICES empty',score_tolerance=dict(atol=1e-12,rtol=1e-12),metric_tolerance=1e-8,primary_comparison='D-BS minus D-B',secondary=['D-BS minus D-RS','BCE source-shared vs ridge source-shared; overall BS-RS includes CT-only loss differences'],interpretation=dict(no_new_binary_success_threshold=True,look_for='multiple shared diseases improve beyond B; gains not dominated by Atelectasis with20devnegatives; T0 harm does not cancel new gains; source/overall tradeoffs acceptable',mixed_or_insufficient='low-support-only gain, substantial T0/CT Cardiomegaly loss, or offsetting source/overall effects; stop expansion',no_significance_claim=True,no_automatic_extensions=True),prohibited=['GPU compute','backbone forward/backward','raw images','test','DRR training','new features','new lambda search','new encoder/seed','per-disease cherry-picked heads'],code_sha256={str(p.relative_to(OUTPUT_ROOT)):sha(p) for folder in ['code','scripts'] for p in (OUTPUT_ROOT/folder).glob('*.py')})
write(OUTPUT_ROOT/'freeze.json',freeze);write(OUTPUT_ROOT/'freeze.sha256.json',dict(sha256=sha(OUTPUT_ROOT/'freeze.json')))
write(OUTPUT_ROOT/'configs/run.json',{k:freeze[k] for k in ['new_settings','lambda_value','seed','threads','device','optimizer','score_tolerance','metric_tolerance','fit_rows']})
write(OUTPUT_ROOT/'evidence/preparation_cost.json',dict(total_seconds=time.monotonic()-start,read_hash_seconds=hash_seconds,feature_finite_check_seconds=finite_seconds,baseline_eval_seconds=baseline_seconds,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
write(OUTPUT_ROOT/'audit.json',dict(utc=utc(),host=platform.node(),user=os.environ.get('USER'),python=sys.executable,python_version=platform.python_version(),torch=torch.__version__,numpy=np.__version__,imports={m.__name__:m.__file__ for m in [torch,np]},roots=dict(source=str(SOURCE_ROOT),output=str(OUTPUT_ROOT)),freeze_sha256=sha(OUTPUT_ROOT/'freeze.json'),source_assets_sha256=hashes,no_dependencies_added=True,backbone_forward=0,backbone_backward=0,gpu_compute=0))
write(OUTPUT_ROOT/'completion.json',dict(status='PREPARED',utc=utc(),setting='D-BS',rows_fitted=0,required_rows=10))
print('FROZEN_READY',time.monotonic()-start,flush=True)
