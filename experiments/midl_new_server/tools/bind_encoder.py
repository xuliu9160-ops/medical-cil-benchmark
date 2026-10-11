"""Bind ordinary3/ordinary4 common encoder to an existing or regenerated DINO T0."""
import argparse,json,hashlib,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);p.add_argument('--seed',type=int,choices=[2027,2028,2029],required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--regenerated',action='store_true',help='Allow a new tensor digest; records the distinction explicitly');a=p.parse_args()
 import torch
 sys.path.insert(0,str(a.work/'new_methods/code'))
 from new_methods import encoder_subset
 from remcil.training.checkpoint import model_state_sha256
 cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
 assert cp.get('model_init_seed')==a.seed, 'checkpoint seed differs'
 assert cp.get('current_stage')=='T0' and cp.get('epoch')==10 and cp.get('global_step')==9050,'Need completed 9050-update T0'
 sd=encoder_subset(cp['model_state_dict']);tensor_sha=model_state_sha256(sd)
 f=a.work/'new_methods/dependencies.frozen.json';d=json.loads(f.read_text());old=d[f'ordinary4_s{a.seed}_preadapt']['asset']
 if not a.regenerated and tensor_sha!=old['encoder_tensor_sha256']:raise ValueError('Historical tensor digest differs; use --regenerated only for deliberate regeneration')
 asset={'path':str(a.checkpoint.resolve()),'file_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'encoder_tensor_sha256':tensor_sha,'historical_updates':9050,'regenerated':a.regenerated}
 for proto in ['ordinary4','ordinary3']:d[f'{proto}_s{a.seed}_preadapt'].update(status='AVAILABLE_VERIFIED',asset=asset)
 f.write_text(json.dumps(d,indent=2));print('Encoder bound; freeze new_methods/p2l before starting their runs.')
if __name__=='__main__':main()
