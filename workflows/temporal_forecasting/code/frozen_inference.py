"""Load historical parameters unchanged; no optimization, calibration fitting or new-label selection."""
from __future__ import annotations
import copy,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,Dataset
from common import *
from checkpoints import load_checked
from train_revised import build_model
from stage_training import build as build_external
from stage_data import load_common,attach_flow,prepare_flow
from solar_reference import clear_ghi
from historical_identity import (VERIFICATION_SCHEMA, validate_historical_targets,
                                 validate_historical_times, validate_historical_predictions)

class EvaluationInputs(Dataset):
    """Targets are deliberately not returned to the model."""
    def __init__(self,data,ids,config,source):
        self.d=data;self.ids=np.asarray(ids);self.c=config;self.source=source
        self.numeric_indices=[i for i,n in enumerate(FEATURES) if config.get('feature_set','ghi_cloud')!='ghi' or n.startswith('x_ghi_')]
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=int(self.ids[i]);d=self.d;c=self.c;kind=c.get('kind');x=d['X'][j,self.numeric_indices].astype(np.float32)
        if c.get('mode')=='numeric':image=np.empty((0,),np.float32)
        else:
            ix=d['window_indices'][j]
            if kind=='wacnn_adapted':image=d['frames_rgb'][ix[-1]].astype(np.float32)/255.
            elif kind=='tmmf_adapted':
                image=d['_flow'][d['_flow_ix'][j]];x=np.concatenate([x,d['_clear_history'][j]])
            elif c.get('representation')=='rgb':image=d['frames_rgb'][ix[1:]].astype(np.float32)/255.
            else:
                f=d['frames_gray'][ix].astype(np.float32)/255.;change=np.diff(f,axis=0)
                if c.get('representation','events')=='differences':image=np.stack([np.maximum(change,0),np.maximum(-change,0)],axis=1)
                else:image=np.stack([change>c.get('theta',.08),change < -c.get('theta',.08)],axis=1).astype(np.float32)
            if self.source=='v07' and c.get('visual_information')=='withheld':image=np.zeros_like(image)
        return torch.from_numpy(x),torch.tensor(d['R'][j],dtype=torch.float32),torch.from_numpy(np.array(image,copy=True))

def code_compatibility(c,source):
    for key,want in c.get('implementation_hashes',{}).items():
        if source=='v03':p=ROOT/'vendor/legacy_v03'/key
        elif source=='v06':p=ROOT/'vendor'/key if key.startswith('legacy_v03/') else ROOT/'vendor/code'/key
        else:
            if key.startswith('vendor_v06/'):
                k=key.removeprefix('vendor_v06/');p=ROOT/'vendor'/k if k.startswith('legacy_v03/') else ROOT/'vendor/code'/k
            elif key.startswith('code/'):p=ROOT/'vendor_v07'/key
            else:raise ValueError('Unrecognized historical implementation key '+key)
        if not p.is_file() or digest(p)!=want:raise ValueError('Historical code hash mismatch '+str(p))

def load_model(project,item,device):
    rd=run_dir(project,item);conf=read_json(rd/'config.json');c=conf['scientific_config']
    code_compatibility(c,item['source']);ck=load_checked(rd/'best.pt',expected_dataset=OLD_DATA,expected_config=c)
    if fingerprint(conf['scalers'])!=fingerprint(ck['scalers']):raise ValueError('Scaler identity mismatch '+item['run'])
    if c['seed']!=item['seed']:raise ValueError('Seed mismatch')
    if item['source']=='v03':m=build_model(c,5 if c['feature_set']=='ghi' else 9)
    else:m=build_external(c)
    if c.get('mode')=='residual_pretrained' or c.get('kind')=='gate':m.freeze_numeric()
    m.load_state_dict(ck['model_state'],strict=True);m.to(device);m.eval();m.requires_grad_(False)
    return m,c,ck['scalers']

@torch.inference_mode()
def predict(model,data,ids,c,sc,source,device):
    parts={k:[] for k in ['prediction','base','raw','alpha','delta']}
    loader=DataLoader(EvaluationInputs(data,ids,c,source),batch_size=int(c.get('batch_size',128)),shuffle=False,num_workers=0)
    for x,r,img in loader:
        o=model(x.to(device),img.to(device) if img.numel() else None,r.to(device),sc['r_mu'],sc['r_std'])
        for k in parts:
            if o.get(k) is not None:parts[k].append(o[k].detach().cpu().numpy())
    out={k:np.concatenate(v) for k,v in parts.items() if v};quantile=bool(c['quantile'])
    mean=np.asarray(sc['y_mean']);std=np.asarray(sc['y_std'])
    for k in ['prediction','base','raw']:
        if k in out:out[k]=out[k]*std[None,:,None]+mean[None,:,None] if quantile else out[k]*std+mean
    if 'delta' in out:out['delta']=out['delta']*std[None,:,None] if quantile else out['delta']*std
    if any(not np.isfinite(v).all() for v in out.values()):raise FloatingPointError('Nonfinite frozen prediction')
    return out

def frame_from(data,ids,o,c):
    ids=np.asarray(ids);f=pd.DataFrame({'issue_time':pd.to_datetime(data['issue_ns'][ids],utc=True).astype(str)})
    p=o['prediction'];quantile=c['quantile']
    for j,h in enumerate(H):
        f[f'y_{h}m']=data['Y'][ids,j].astype(float);f[f'prediction_{h}m']=p[:,j,1] if quantile else p[:,j]
        if quantile:
            for k,q in enumerate(Q):
                f[f'q{q}_{h}m']=p[:,j,k]
                if 'base' in o:f[f'base_q{q}_{h}m']=o['base'][:,j,k]
                if 'raw' in o:f[f'raw_q{q}_{h}m']=o['raw'][:,j,k]
        elif 'base' in o:f[f'base_{h}m']=o['base'][:,j]
    if 'alpha' in o:f['alpha']=o['alpha']
    return f

def augment(data):
    ti=data['issue_ns'][:,None]-np.array([60,30,20,10,0],np.int64)[None]*60_000_000_000
    data['_clear_history']=(clear_ghi(pd.to_datetime(ti.ravel(),utc=True)).reshape(-1,5)/1200.).astype(np.float32)
    return data

def historic_verify(project,out,device):
    project,out=Path(project),Path(out)
    records=[];items=panel();expected_runs={item['run'] for item in items}
    marker=out/'audit/historical_compatibility_complete.json'
    if marker.exists():
        rec=read_json(marker);verify_files(out,rec['artifacts'])
        if (rec.get('verification_schema')!=VERIFICATION_SCHEMA
                or rec.get('models')!=len(items)
                or len(rec.get('records',[]))!=len(items)
                or {r['run'] for r in rec['records']}!=expected_runs):
            raise ValueError('Historical verification schema/panel changed; use the corrected output directory')
        return rec
    data=load_common(project/'revisions/v03_gpu/image_cohort/image_matched.npz')
    ids=np.flatnonzero(data['split']=='validation')
    if len(ids)!=613:raise ValueError('Historical validation sample count differs')

    # Check ALL historical targets first, before loading a model or the flow cache.
    # This is old validation data only. No June/July values are inspected here.
    old_frames={};target_checks={};source_hashes={}
    for item in items:
        old_path=run_dir(project,item)/'predictions_validation.csv'
        old=pd.read_csv(old_path,float_precision='round_trip')
        times=pd.DatetimeIndex(pd.to_datetime(old.issue_time,utc=True)).as_unit('ns').asi8
        validate_historical_times(times,data['issue_ns'][ids])
        check=validate_historical_targets(
            old[[f'y_{h}m' for h in H]].to_numpy(float),data['Y'][ids],item['source'])
        old_frames[item['run']]=old;target_checks[item['run']]=check
        source_hashes[item['run']]=digest(old_path)
        print('HISTORICAL TARGETS VERIFIED',item['run'],check['policy'],
              'max_raw_difference_wm2=',check['max_raw_difference_wm2'],flush=True)
    target_audit={'verification_schema':VERIFICATION_SCHEMA,'models':len(items),
                  'validation_samples':len(ids),'new_month_scores_used':False,
                  'records':[{**item,'validation_csv_sha256':source_hashes[item['run']],
                              'target_check':target_checks[item['run']]} for item in items]}
    atomic_json(out/'audit/historical_targets_verified.json',target_audit)
    attach_flow(data,project/'revisions/v06_external_gate/flow_cache')
    for item in items:
        dest=out/'audit/historical_reproduction'/item['run'];dest.mkdir(parents=True,exist_ok=True)
        p=dest/'complete.json'
        if p.exists():
            r=read_json(p)
            if r['checkpoint_sha256']!=digest(run_dir(project,item)/'best.pt'):raise ValueError('Changed checkpoint')
            if (r.get('verification_schema')!=VERIFICATION_SCHEMA
                    or r.get('validation_csv_sha256')!=source_hashes[item['run']]
                    or r.get('target_check')!=target_checks[item['run']]):
                raise ValueError('Cached historical verification differs; do not mix verification versions')
            records.append(r);continue
        model,c,sc=load_model(project,item,device);o=predict(model,data,ids,c,sc,item['source'],device)
        frame=frame_from(data,ids,o,c);old=old_frames[item['run']]
        cols=[f'prediction_{h}m' for h in H]
        if c['quantile']:cols+=[f'q{q}_{h}m' for h in H for q in Q]
        diff=validate_historical_predictions(frame[cols].to_numpy(float),
                                               old[cols].to_numpy(float),item['run'])
        r={'run':item['run'],'family':item['family'],'seed':item['seed'],'checkpoint_sha256':digest(run_dir(project,item)/'best.pt'),
           'max_difference_wm2':diff,'validation_samples':len(ids),'new_month_scores_used':False,
           'verification_schema':VERIFICATION_SCHEMA,'validation_csv_sha256':source_hashes[item['run']],
           'target_check':target_checks[item['run']]}
        atomic_json(p,r);records.append(r);print('HISTORICAL VERIFIED',item['run'],diff,flush=True)
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    artifacts={str((out/'audit/historical_targets_verified.json').relative_to(out)):digest(out/'audit/historical_targets_verified.json')}
    for item in items:
        p=out/'audit/historical_reproduction'/item['run']/'complete.json'
        artifacts[str(p.relative_to(out))]=digest(p)
    result={'models':len(items),'verification_schema':VERIFICATION_SCHEMA,'records':records,'artifacts':artifacts}
    atomic_json(marker,result);return result

def historical_calibration(project,item):
    rd=run_dir(project,item);c=read_json(rd/'config.json')['scientific_config']
    if not c['quantile']:return None
    if item['source']=='v07':return {'status':'raw_only_no_previously_fitted_calibration','adjustment':None}
    if item['source']=='v06':
        rec=read_json(rd/'evaluation.json')['calibration']
        if rec['fit_split']!='calibration' or rec['n']!=651:raise ValueError('Old calibration provenance differs')
        return {'status':'frozen_historical_april','adjustment':rec['expansion_wm2'],'source_sha256':digest(rd/'evaluation.json'),'n':651}
    p=rd/'predictions_calibration.csv';old=pd.read_csv(p,float_precision='round_trip')
    dates=pd.to_datetime(old.issue_time,utc=True).dt.tz_convert(TZ)
    if len(old)!=651 or not ((dates>=pd.Timestamp('2026-04-15',tz=TZ))&(dates<pd.Timestamp('2026-04-29',tz=TZ))).all():raise ValueError('Old calibration period differs')
    y=old[[f'y_{h}m' for h in H]].to_numpy(float);lo=old[[f'q10_{h}m' for h in H]].to_numpy(float);hi=old[[f'q90_{h}m' for h in H]].to_numpy(float)
    scores=np.maximum(np.maximum(lo-y,y-hi),0);delta=np.sort(scores,axis=0)[521]
    return {'status':'frozen_historical_april_reconstructed_from_original_exports','adjustment':delta.tolist(),'source_sha256':digest(p),'n':651}

def infer_all(project,out,device):
    project,out=Path(project),Path(out)
    if not (out/'audit/historical_compatibility_complete.json').exists():raise ValueError('Historical reproduction gate not complete')
    prepared=read_json(out/'audit/preparation_complete.json');verify_files(out,prepared['artifacts'])
    completion=[]
    for month in MONTHS:
        path=out/f'data/common_{month}.npz';data=augment(load_npz(path));data['_dataset_id']=digest(path)
        # Optical flow is deterministic preprocessing, not a fitted statistic.
        flowdir=out/'cache/flow'/month;prepare_flow(data,flowdir);attach_flow(data,flowdir)
        for item in panel():
            dest=out/'predictions'/month/item['run'];dest.mkdir(parents=True,exist_ok=True)
            ident={'checkpoint_sha256':digest(run_dir(project,item)/'best.pt'),'dataset_sha256':data['_dataset_id'],
                   'flow_sha256':data.get('_flow_sha256'),'plan_sha256':fingerprint(scientific_plan()),'family':item['family'],'seed':item['seed'],'month':month}
            immutable(dest/'identity.json',ident)
            marker=dest/'complete.json'
            if marker.exists():
                rec=read_json(marker);verify_files(dest,rec['artifacts']);completion.append(str(marker.relative_to(out)));continue
            model,c,sc=load_model(project,item,device);chunks=[];step=int(c.get('batch_size',128))
            for start in range(0,len(data['X']),step):
                ids=np.arange(start,min(start+step,len(data['X'])));cache=dest/'batches'/f'{start:07d}.npz'
                if cache.exists():
                    o=load_npz(cache)
                    if not np.array_equal(o.pop('issue_ns'),data['issue_ns'][ids]):raise ValueError('Batch time mismatch')
                else:
                    o=predict(model,data,ids,c,sc,item['source'],device);atomic_npz(cache,issue_ns=data['issue_ns'][ids],**o)
                chunks.append(frame_from(data,ids,o,c))
            allpred=pd.concat(chunks,ignore_index=True);final=dest/'predictions.csv';tmp=dest/'predictions.writing.csv';allpred.to_csv(tmp,index=False);os.replace(tmp,final)
            cal=historical_calibration(project,item);atomic_json(dest/'calibration_policy.json',cal or {'status':'point_model'})
            if cal and cal['adjustment'] is not None:
                delta=np.asarray(cal['adjustment']);f=allpred[['issue_time']].copy()
                for j,h in enumerate(H):f[f'lower80_{h}m']=allpred[f'q10_{h}m']-delta[j];f[f'upper80_{h}m']=allpred[f'q90_{h}m']+delta[j]
                f.to_csv(dest/'frozen_intervals.csv',index=False)
            names=['identity.json','predictions.csv','calibration_policy.json']+(['frozen_intervals.csv'] if (dest/'frozen_intervals.csv').exists() else [])
            rec={'status':'frozen_inference_complete','n':len(allpred),'quantile':c['quantile'],'identity':ident,'artifacts':{n:digest(dest/n) for n in names}}
            atomic_json(marker,rec);completion.append(str(marker.relative_to(out)));print('INFERENCE SAVED',month,item['run'],'n',len(allpred),flush=True)
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
        del data
    atomic_json(out/'audit/inference_complete.json',{'month_model_evaluations':96,'new_training_runs':0,'new_month_scores_computed':False,
        'artifacts':{n:digest(out/n) for n in completion}})
