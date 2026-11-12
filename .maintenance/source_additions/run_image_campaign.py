"""Staged image-matched campaign, to execute beside the full ASI cache.

This runner has not executed the full corpus in the development CPU session.
It uses the shared tested trainer and rejects absent image tensors/checkpoints.
No modern literature comparator or PV-storage simulator is disguised as a mode.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json
from pathlib import Path
import torch
from train_revised import train,default_config
from checkpoints import sha256_file,load_checked

def name(mode,encoder,representation,features,quantile,suffix,seed):
    return f"image_{mode}_{encoder}_{representation}_{features}{suffix}_{'quantile' if quantile else 'point'}_seed{seed}"

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--root',required=True)
    p.add_argument('--stage',choices=['core','ablations','probabilistic'],required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--epochs',type=int,default=80)
    a=p.parse_args();root=Path(a.root);(root/'runs').mkdir(parents=True,exist_ok=True);(root/'audit').mkdir(exist_ok=True);torch.set_num_threads(2)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; do not silently run the full image campaign on CPU.')
    # Six tuple fields: mode, encoder, representation, feature set, suffix, config changes.
    if a.stage=='core':
        specs=[('numeric','snn','events',f,'',{}) for f in ['ghi','ghi_cloud']]
        specs += [(m,e,'events','ghi_cloud','',{}) for m in ['direct_fusion','residual_gated'] for e in ['cnn','snn']]
        specs += [(m,'snn','events','ghi_cloud','',{}) for m in ['residual_ungated','residual_pretrained']]
        quantile=False
    elif a.stage=='ablations':
        specs=[('residual_gated','snn','events','ghi_cloud','_no_penalty',{'gate_penalty':0.}),
               ('residual_gated','snn','events','ghi_cloud','_no_motion_inputs',{'motion_aware':False}),
               ('residual_gated','snn','events','ghi_cloud','_no_variability_weight',{'ramp_weighting':False})]
        specs += [('direct_fusion',e,r,'ghi_cloud','',{}) for e in ['cnn','snn'] for r in ['differences','rgb']]
        quantile=False
    else:
        specs=[(m,'snn','events','ghi_cloud','',{}) for m in ['numeric','direct_fusion','residual_gated','residual_pretrained']]
        quantile=True
    declared=[]
    dataset_id=sha256_file(a.data)
    for mode,encoder,representation,features,suffix,changes in specs:
        for seed in a.seeds:
            c=default_config(seed,features,quantile,mode);c.update(input_normalization='train_standard',encoder=encoder,
                  representation=representation,image_channels=3 if representation=='rgb' else 2,**changes)
            rd=root/'runs'/name(mode,encoder,representation,features,quantile,suffix,seed)
            declared.append({'run':rd.name,'config':c})
    (root/'audit'/f'planned_{a.stage}.json').write_text(json.dumps({'dataset_sha256':dataset_id,'runs':declared},indent=2))
    for item in declared:
        c=item['config'];rd=root/'runs'/item['run']
        if (rd/'run_summary.json').exists():
            summary=json.loads((rd/'run_summary.json').read_text())
            if summary['dataset_id']!=dataset_id:raise ValueError('Completed run belongs to a different dataset: '+rd.name)
            ck=load_checked(rd/'last.pt',expected_dataset=dataset_id)
            load_checked(rd/'best.pt',expected_dataset=dataset_id)
            for key,value in c.items():
                if ck['scientific_config'].get(key)!=value:raise ValueError('Completed run configuration differs: '+rd.name+' / '+key)
            for filename,expected in ck['scientific_config']['implementation_hashes'].items():
                if sha256_file(Path(__file__).parent/filename)!=expected:raise ValueError('Completed run implementation differs: '+filename)
            if ck['bad_epochs']>=c['patience'] or ck['epoch']>=a.epochs:continue
        pre=None
        if c['mode']=='residual_pretrained':
            pre=root/'runs'/name('numeric','snn','events','ghi_cloud',quantile,'',c['seed'])/'best.pt'
            if not pre.exists():raise FileNotFoundError(f'Run matching numerical stage first: {pre}')
        train(a.data,rd,c,a.epochs,a.device,resume=(rd/'last.pt').exists(),pretrained_state=pre)
if __name__=='__main__':main()
