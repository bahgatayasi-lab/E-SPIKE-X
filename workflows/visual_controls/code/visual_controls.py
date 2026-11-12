"""Six paired fits and validation-only sensitivity of saved v0.6 checkpoints.

All source files are read-only. The zero-input training control preserves the full
architecture but admits no sample-specific direct sky tensor or event-rate proxy.
Cloud percentages remain in numeric inputs: this is not an image-independent sensor control.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, contextlib, copy, importlib.metadata, json, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'vendor_v06'
sys.path.insert(0,str(VENDOR/'code'));sys.path.insert(0,str(VENDOR/'legacy_v03'))
from models import ForecastModel
from checkpoints import sha256_file, fingerprint, load_checked
from stage_data import load_common, fit_scalers, make_loader, json_save, EXPECTED_DATASET
import stage_training as trainer
from protocol import plan as old_plan, implementation_hashes as old_hashes
from run_stage import configure_runtime, local_lock, immutable_json
from paired_analysis import paired_ci
from audit_v06_exports import arrays

H=[10,20,30,60];Q=[10,50,90]
CONDITIONS=['original','zero_visual','zero_visual_keep_rate','reverse_order','permuted_window_keep_rate']

class InformationControl(ForecastModel):
    """Same parameterization and initial random draws; mask before every visual operation."""
    def __init__(self, visual_information='retained', **kwargs):
        if visual_information not in ['retained','withheld']:raise ValueError('Unknown information control')
        super().__init__(**kwargs);self.visual_information=visual_information
    def forward(self,xnum,ximg=None,r=None,r_mu=0.,r_std=1.):
        if self.visual_information=='withheld':
            if ximg is None:raise ValueError('Image tensor shape is required for equal-architecture control')
            ximg=torch.zeros_like(ximg)
        return super().forward(xnum,ximg,r,r_mu,r_std)

def build_control(c):
    return InformationControl(visual_information=c['visual_information'],in_dim=9,mode='residual_pretrained',
        quantile=True,encoder=c.get('encoder','snn'),channels=2,img_size=64,motion_aware=True,
        t_steps=4,input_normalization='train_standard')

def implementation_hashes():
    hashes={'vendor_v06/'+k:v for k,v in old_hashes().items()}
    for name in ['visual_controls.py','paired_analysis.py','audit_v06_exports.py']:
        hashes['code/'+name]=sha256_file(ROOT/'code'/name)
    return hashes

def plan_controls():
    base=next(copy.deepcopy(x['config']) for x in old_plan()['runs'] if x['run']=='frozen_quantile_penalty0_seed0')
    runs=[]
    for information in ['retained','withheld']:
        for seed in [0,1,2]:
            c=copy.deepcopy(base);c.update(seed=seed,visual_information=information,family='direct_visual_'+information,
                gate_penalty=0.,validation_only=True)
            runs.append({'run':f'visual_{information}_seed{seed}','config':c})
    return {'version':'v0.7','training_runs':6,'runs':runs,
        'question':'Incremental direct sky-tensor information beyond the same frozen numeric reference and residual capacity',
        'selection':'No hyperparameter search and no test/calibration evaluation in this stage',
        'caveat':'Same architecture and inputs except raw sky tensor. Withheld encoder can learn a constant; cloud metadata remain image-derived.'}

def separate_paths(v03,v06,out):
    a,b,c=[Path(p).resolve() for p in [v03,v06,out]]
    for src in [a,b]:
        if src==c or src.is_relative_to(c) or c.is_relative_to(src):
            raise ValueError('New output must be separate from and not enclose either source directory')
    if a==b:raise ValueError('v03 and v06 sources must differ')

@torch.no_grad()
def controlled_forward(model,x,images,r,sc,condition,donor=None):
    """Fixed model, artificial interventions. Never a physical/causal attribution claim."""
    if condition=='original':return model(x,images,r,sc['r_mu'],sc['r_std'])
    if condition in ['zero_visual','zero_visual_keep_rate']:modified=torch.zeros_like(images)
    elif condition=='reverse_order':modified=images.flip(1)
    elif condition=='permuted_window_keep_rate':
        if donor is None:raise ValueError('Donor tensor required')
        modified=donor
    else:raise ValueError(condition)
    if condition not in ['zero_visual_keep_rate','permuted_window_keep_rate']:
        return model(x,modified,r,sc['r_mu'],sc['r_std'])
    base,nf,nraw=model.num(x);vf=model.img(modified,T=model.t_steps)
    f=torch.cat([vf,nf],1);delta=model.head(f).reshape(-1,4,3)
    original_rate=images.mean((1,2,3,4));proxy=torch.clamp((r-sc['r_mu'])/(sc['r_std']+1e-6),-2,4)
    gi=torch.cat([f,original_rate[:,None],proxy[:,None]],1)
    alpha=torch.sigmoid(model.gate(gi).squeeze(1)+model.gate_bias)
    raw=base+alpha[:,None,None]*delta
    return {'prediction':torch.sort(raw,dim=-1).values,'raw':raw,'base':base,'alpha':alpha,'delta':delta}

def checkpoint_sources(v03,v06):
    rows=[]
    for seed in [0,1,2]:
        pre=v03/'runs'/f'image_numeric_snn_events_ghi_cloud_quantile_seed{seed}'/'best.pt'
        ck=load_checked(pre,expected_dataset=EXPECTED_DATASET);c=ck['scientific_config']
        if c['seed']!=seed or c['mode']!='numeric' or not c['quantile'] or c['feature_set']!='ghi_cloud':
            raise ValueError('Wrong frozen numeric reference')
        for penalty in ['0.1','0']:
            rd=v06/'runs'/f'frozen_quantile_penalty{penalty}_seed{seed}'
            cfg=json.loads((rd/'config.json').read_text())['scientific_config']
            fit=json.loads((rd/'fit_complete.json').read_text())
            if cfg['implementation_hashes']!=old_hashes():raise ValueError('v0.6 implementation differs from bundled original')
            if cfg['pretrained_sha256']!=sha256_file(pre):raise ValueError('Frozen numerical source differs')
            if fit['config_hash']!=fingerprint(cfg):raise ValueError('v06 fit/config mismatch')
            if sha256_file(rd/'predictions_validation.csv')!=fit['artifacts']['predictions_validation.csv']:
                raise ValueError('Original validation export changed')
            source=load_checked(rd/'best.pt',expected_dataset=EXPECTED_DATASET,expected_config=cfg)
            if sha256_file(rd/'best.pt')!=fit['artifacts']['best.pt']:raise ValueError('Wrong v06 best checkpoint')
            if sha256_file(pre)!=fit['initialization']['pretrained_file_sha256']:raise ValueError('Frozen provenance mismatch')
            rows.append({'run':rd.name,'checkpoint_sha256':sha256_file(rd/'best.pt'),
                         'validation_csv_sha256':sha256_file(rd/'predictions_validation.csv'),
                         'pretrained_sha256':sha256_file(pre),'config_hash':fingerprint(cfg)})
    return rows

def diagnostics(v03,v06,out,data,device):
    ix=np.flatnonzero(data['split']=='validation');n=len(ix)
    if n!=613:raise ValueError('Unexpected validation cohort')
    rng=np.random.default_rng(20261109);order=rng.permutation(n);mapping=np.empty(n,int)
    mapping[order]=np.roll(order,1)
    if np.any(mapping==np.arange(n)):raise AssertionError('Donor mapping contains a self pair')
    pd.DataFrame({'recipient_ns':data['issue_ns'][ix],'donor_ns':data['issue_ns'][ix[mapping]]}).to_csv(out/'audit/donor_mapping.csv',index=False)
    summaries=[]
    for penalty in ['0.1','0']:
        for seed in [0,1,2]:
            name=f'frozen_quantile_penalty{penalty}_seed{seed}';rd=v06/'runs'/name;dest=out/'diagnostics'/name
            dest.mkdir(parents=True,exist_ok=True)
            config=json.loads((rd/'config.json').read_text())['scientific_config']
            ck=load_checked(rd/'best.pt',expected_dataset=data['_dataset_id'],expected_config=config)
            ident={'run':name,'checkpoint_sha256':sha256_file(rd/'best.pt'),'dataset_id':data['_dataset_id'],
                'code':implementation_hashes(),'runtime':trainer.runtime_identity(),'device':device,'conditions':CONDITIONS,
                'split':'validation','replication_tolerance':.001,'donor_seed':20261109}
            marker=dest/'completed.json'
            if marker.exists():
                rec=json.loads(marker.read_text())
                if rec['identity']!=ident:raise ValueError('Diagnostic identity changed; preserve outputs and use a new folder')
                for f,digest in rec['artifacts'].items():
                    if sha256_file(dest/f)!=digest:raise ValueError('Diagnostic artifact mismatch')
                summaries.append(pd.read_csv(dest/'metrics.csv'));print('SKIP diagnostic',name,flush=True);continue
            model=ForecastModel(9,mode='residual_pretrained',quantile=True,encoder='snn',channels=2,img_size=64,
                                motion_aware=True,t_steps=4,input_normalization='train_standard').to(device)
            model.freeze_numeric();model.load_state_dict(ck['model_state']);model.eval();sc=ck['scalers']
            prior=pd.read_csv(rd/'predictions_validation.csv')
            if not np.array_equal(pd.to_datetime(prior.issue_time,utc=True).astype('int64'),data['issue_ns'][ix]):
                raise ValueError('Validation timestamps differ')
            truth=data['Y'][ix].astype(float);basep=None;rows=[];maximum=0.
            for condition in CONDITIONS:
                collected={k:[] for k in ['prediction','raw','base','alpha','delta']}
                dl=make_loader(data,ix,sc,config);donors=make_loader(data,ix[mapping],sc,config)
                for batch,donor_batch in zip(dl,donors):
                    x,y,r,images=batch;donor=donor_batch[-1]
                    o=controlled_forward(model,x.to(device),images.to(device),r.to(device),sc,condition,donor.to(device))
                    for k in collected:
                        if o.get(k) is not None:collected[k].append(o[k].cpu().numpy())
                result={k:np.concatenate(v) for k,v in collected.items() if v}
                ys=np.asarray(sc['y_std']);ym=np.asarray(sc['y_mean'])
                for k in ['prediction','raw','base']:result[k]=result[k]*ys[None,:,None]+ym[None,:,None]
                result['delta_wm2']=result['delta']*ys[None,:,None];result['ids']=ix
                if not all(np.isfinite(v).all() for v in result.values()):raise FloatingPointError('Nonfinite diagnostic output')
                frame=trainer.prediction_frame(data,'validation',result,True)
                if condition=='original':
                    cols=[k for k in frame.columns if k not in ['issue_time','split']]
                    if not set(cols).issubset(prior):raise ValueError('Source decomposition schema missing')
                    maximum=float(abs(frame[cols].to_numpy(float)-prior[cols].to_numpy(float)).max())
                    if maximum>.001:raise ValueError(f'Original checkpoint reproduction failed: {maximum}')
                    basep=result['prediction'].copy()
                frame.insert(2,'condition',condition);frame.to_csv(dest/f'predictions_{condition}.csv',index=False)
                metric=trainer.metric_dict(truth,result['prediction'],True)
                for j,h in enumerate(H):
                    row={'run':name,'seed':seed,'penalty':float(penalty),'condition':condition,'horizon_min':h,
                         'n':n,'mean_alpha':float(result['alpha'].mean()),
                         'mean_abs_quantile_prediction_change':float(abs(result['prediction'][:,j]-basep[:,j]).mean())}
                    row.update({k:float(v[j]) for k,v in metric.items() if k!='n'});rows.append(row)
                print('DIAGNOSTIC',name,condition,flush=True)
            frame=pd.DataFrame(rows);frame.to_csv(dest/'metrics.csv',index=False);summaries.append(frame)
            files=['metrics.csv']+[f'predictions_{c}.csv' for c in CONDITIONS]
            json_save(marker,{'identity':ident,'original_replication_max_difference':maximum,
                 'artifacts':{f:sha256_file(dest/f) for f in files},
                 'scope':'Validation-only artificial input sensitivity; no physical sensor failure or causal attribution claim'})
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
    pd.concat(summaries,ignore_index=True).to_csv(out/'audit/diagnostic_metrics.csv',index=False)
    json_save(out/'audit/diagnostics_complete.json',{'completed_checkpoints':6,'conditions':5,'split':'validation'})

def declare(v03,out,data):
    p=plan_controls()
    for item in p['runs']:
        c=item['config'];c.update(implementation_hashes=implementation_hashes(),runtime=trainer.runtime_identity(),
            pretrained_sha256=sha256_file(v03/'runs'/f"image_numeric_snn_events_ghi_cloud_quantile_seed{c['seed']}"/'best.pt'))
    p['dataset_id']=data['_dataset_id'];immutable_json(out/'audit/declaration.json',p);return p

def summarize(out,declared):
    allrows=[];pairs=[]
    for item in declared['runs']:
        rd=out/'runs'/item['run'];c=item['config']
        if not trainer.verify_completed(rd,c,declared['dataset_id']):raise ValueError('Incomplete paired campaign')
        if (rd/'predictions_test.csv').exists() or (rd/'predictions_calibration.csv').exists():
            raise ValueError('v07 validation-only boundary violated')
        fit=json.loads((rd/'fit_complete.json').read_text())
        for j,h in enumerate(H):
            allrows.append({'run':rd.name,'condition':c['visual_information'],'seed':c['seed'],'horizon_min':h,
                **{k:float(v[j]) for k,v in fit['validation_metrics'].items() if k!='n'}})
    for seed in [0,1,2]:
        a=out/'runs'/f'visual_retained_seed{seed}';b=out/'runs'/f'visual_withheld_seed{seed}'
        ia=json.loads((a/'initialization.json').read_text());ib=json.loads((b/'initialization.json').read_text())
        for k in ['model_sha256','frozen_numeric_sha256','pretrained_file_sha256']:
            if ia[k]!=ib[k]:raise ValueError('Pair initialization or frozen reference differs')
        ca=json.loads((a/'config.json').read_text())['scientific_config'];cb=json.loads((b/'config.json').read_text())['scientific_config']
        if {k for k in ca if ca[k]!=cb[k]}!={'visual_information','family'}:raise ValueError('Additional pair difference')
        pairs.append({'seed':seed,'identical_initial_state':True,'identical_frozen_reference':True,
                      'information_difference':'direct sky tensor and its rate; numeric inputs unchanged'})
    pd.DataFrame(allrows).to_csv(out/'audit/paired_validation_metrics.csv',index=False)
    preds={};times=None;y=None
    for condition in ['retained','withheld']:
        values=[]
        for seed in [0,1,2]:
            f=pd.read_csv(out/'runs'/f'visual_{condition}_seed{seed}'/'predictions_validation.csv')
            yy,pp=arrays(f,True);tt=pd.to_datetime(f.issue_time,utc=True)
            if y is None:y=yy;times=tt
            elif not np.array_equal(y,yy) or not np.array_equal(times.astype('int64'),tt.astype('int64')):
                raise ValueError('Paired validation cohort mismatch')
            values.append(pp)
        preds[condition]=np.stack(values)
    rows=[]
    for metric in ['rmse','pinball','coverage']:
        a=preds['retained'];b=preds['withheld']
        if metric=='rmse':a=a[:,:,:,1];b=b[:,:,:,1]
        for row in paired_ci(a,b,y,times,metric=metric):
            rows.append({'comparison':'retained minus withheld','split':'validation',**row})
    pd.DataFrame(rows).to_csv(out/'audit/paired_validation_bootstrap.csv',index=False)
    json_save(out/'audit/training_complete.json',{'fits_completed':6,'split':'validation','pairs':pairs,
        'scope':'Same-architecture information control; no test export, no claim of independent generalization'})

def export(out):
    reports=out/'reports';reports.mkdir(exist_ok=True);target=reports/'E_SPIKE_X_v07_Visual_Control_Evidence.zip'
    with zipfile.ZipFile(target.with_suffix('.writing.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.is_relative_to(reports) and p.suffix in ['.json','.csv','.log','.md','.sha256']:
                z.write(p,p.relative_to(out))
    os.replace(target.with_suffix('.writing.zip'),target);return target

def main():
    p=argparse.ArgumentParser();p.add_argument('--v03',type=Path,required=True);p.add_argument('--v06',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--stage',choices=['preflight','diagnostics','train','summarize','export','all'],default='all');a=p.parse_args()
    separate_paths(a.v03,a.v06,a.out);a.out.mkdir(parents=True,exist_ok=True);(a.out/'audit').mkdir(exist_ok=True)
    configure_runtime();trainer.build=build_control
    with local_lock(a.out):
        try:
            if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required; no silent CPU fallback')
            if importlib.metadata.version('snntorch')!='1.0.0':raise RuntimeError('Use snntorch==1.0.0')
            data=load_common(a.v03/'image_cohort/image_matched.npz')
            source_rows=checkpoint_sources(a.v03,a.v06)
            immutable_json(a.out/'audit/source_identity.json',source_rows)
            env={**trainer.runtime_identity(),'device':a.device};immutable_json(a.out/'audit/runtime.json',env)
            declared=declare(a.v03,a.out,data)
            json_save(a.out/'audit/status.json',{'status':'running','stage':a.stage})
            if a.stage in ['preflight','all']:
                # Tiny real training-sample forward/backward checks, no optimizer update.
                probes=[]
                for information in ['retained','withheld']:
                    c=next(x['config'] for x in declared['runs'] if x['config']['visual_information']==information and x['config']['seed']==0)
                    sc=fit_scalers(data,'gate');pre=a.v03/'runs/image_numeric_snn_events_ghi_cloud_quantile_seed0/best.pt'
                    model=trainer.initialize(c,sc,a.device,pre,data['_dataset_id']);model.train()
                    ids=np.flatnonzero(data['split']=='train')[:2]
                    x,y,r,im=next(iter(make_loader(data,ids,sc,{**c,'batch_size':2})))
                    pred=model(x.to(a.device),im.to(a.device),r.to(a.device),sc['r_mu'],sc['r_std'])['prediction']
                    loss=(pred-y.to(a.device)[:,:,None]).square().mean();loss.backward()
                    if not torch.isfinite(loss) or any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):
                        raise FloatingPointError('Forward/backward preflight failed')
                    probes.append({'condition':information,'status':'finite forward/backward; no optimizer step'})
                    del model
                json_save(a.out/'audit/preflight_complete.json',{'sources_verified':9,'probes':probes})
            if a.stage in ['diagnostics','all']:
                if not (a.out/'audit/preflight_complete.json').is_file():raise RuntimeError('Run preflight first')
                diagnostics(a.v03,a.v06,a.out,data,a.device)
            if a.stage in ['train','all']:
                if not (a.out/'audit/diagnostics_complete.json').is_file():raise RuntimeError('Complete checkpoint reproduction/diagnostics first')
                for i,item in enumerate(declared['runs'],1):
                    c=item['config'];pre=a.v03/'runs'/f"image_numeric_snn_events_ghi_cloud_quantile_seed{c['seed']}"/'best.pt'
                    print(f'TRAIN {i}/6: {item["run"]}',flush=True)
                    json_save(a.out/'audit/status.json',{'status':'running','stage':'train','run':item['run'],'index':i})
                    trainer.train_one(data,a.out/'runs'/item['run'],c,a.device,pre)
            if a.stage in ['summarize','all']:summarize(a.out,declared)
            json_save(a.out/'audit/status.json',{'status':'requested_stage_completed','stage':a.stage,
                'training_complete':(a.out/'audit/training_complete.json').is_file(),
                'diagnostics_complete':(a.out/'audit/diagnostics_complete.json').is_file()})
            if a.stage in ['export','all']:print('EVIDENCE',export(a.out),flush=True)
        except Exception as exc:
            json_save(a.out/'audit/last_failure.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            json_save(a.out/'audit/status.json',{'status':'failed','stage':a.stage,'message':str(exc)})
            raise
if __name__=='__main__':main()
