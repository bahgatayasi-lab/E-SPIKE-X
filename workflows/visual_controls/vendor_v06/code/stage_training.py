"""Validation-only fitting, epoch checkpoints and paired frozen-reference runs."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import hashlib,json,platform,sys,time,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stage_data import make_loader,fit_scalers,json_save,LEGACY
from external_models import WACNNAdapted,TMMFAdapted
from checkpoints import atomic_save,load_checked,make_payload,restore_rng,sha256_file,fingerprint
from models import ForecastModel
from train_revised import seed_all,prediction_loss


def state_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        v=value.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def runtime_identity():
    import importlib.metadata
    result={'python':platform.python_version(),'torch':str(torch.__version__),'cuda':str(torch.version.cuda),'numpy':np.__version__}
    for name in ['pandas','snntorch','opencv-python-headless','opencv-python']:
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    result['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return result


def build(config):
    if config['kind']=='wacnn_adapted':return WACNNAdapted(**config.get('architecture',{}))
    if config['kind']=='tmmf_adapted':return TMMFAdapted(**config.get('architecture',{}))
    if config['kind']=='gate':
        return ForecastModel(9,mode='residual_pretrained',quantile=True,
            encoder=config.get('encoder','snn'),channels=2,img_size=64,motion_aware=True,
            t_steps=4,input_normalization='train_standard')
    raise ValueError('Unknown model kind')


def initialize(config,scalers,device,pretrained=None,dataset_id=None):
    seed_all(config['seed']);model=build(config).to(device)
    if config['kind']=='gate':
        if pretrained is None:raise ValueError('Frozen numerical checkpoint required')
        pre=load_checked(pretrained,expected_dataset=dataset_id)
        sc=pre['scientific_config']
        if sc['seed']!=config['seed'] or sc['mode']!='numeric' or not sc['quantile'] or sc['feature_set']!='ghi_cloud':
            raise ValueError('Wrong frozen numerical checkpoint')
        state={k.removeprefix('num.'):v for k,v in pre['model_state'].items() if k.startswith('num.')}
        model.num.load_state_dict(state);model.freeze_numeric()
        for key in ['y_mean','y_std','r_mu','r_std','x_mean','x_std']:
            if not np.allclose(np.asarray(pre['scalers'][key]),np.asarray(scalers[key]),rtol=1e-6,atol=1e-6):
                raise ValueError('Source/scalers differ: '+key)
    else:
        model.normalizer.mean.copy_(torch.as_tensor(scalers['x_mean'],device=device))
        model.normalizer.std.copy_(torch.as_tensor(scalers['x_std'],device=device))
        if config['kind']=='tmmf_adapted':
            model.clear_normalizer.mean.copy_(torch.as_tensor(scalers['clear_mean'],device=device))
            model.clear_normalizer.std.copy_(torch.as_tensor(scalers['clear_std'],device=device))
    return model


def weights(r,scalers,config):
    if not config['ramp_weighting']:return torch.ones_like(r)
    return 1+config['ramp_k']*torch.sigmoid(torch.clamp((r-scalers['r_mu'])/(scalers['r_std']+1e-6),-2,4))


@torch.no_grad()
def predict(model,data,split,scalers,config,device,include_details=False):
    model.eval();ids=np.flatnonzero(data['split']==split)
    if len(ids)==0:raise ValueError('Empty requested split')
    output={k:[] for k in ['prediction','raw','base','alpha','delta']}
    for x,y,r,image in make_loader(data,ids,scalers,config):
        o=model(x.to(device),image.to(device),r.to(device),scalers['r_mu'],scalers['r_std'])
        for k in output:
            if o.get(k) is not None:output[k].append(o[k].cpu().numpy())
    output={k:np.concatenate(v) for k,v in output.items() if v}
    ys=np.asarray(scalers['y_std']);ym=np.asarray(scalers['y_mean'])
    quantile=config['quantile']
    for k in ['prediction','raw','base']:
        if k in output:
            output[k]=output[k]*ys[None,:,None]+ym[None,:,None] if quantile else output[k]*ys+ym
    if 'delta' in output:
        output['delta_wm2']=output['delta']*ys[None,:,None] if quantile else output['delta']*ys
    output['ids']=ids
    return output


def metric_dict(truth,pred,quantile=False):
    median=pred[:,:,1] if quantile else pred;err=median-truth
    out={'n':len(truth),'rmse':np.sqrt((err**2).mean(0)).tolist(),'mae':abs(err).mean(0).tolist(),'bias':err.mean(0).tolist()}
    if quantile:
        e=truth[:,:,None]-pred;q=np.array([.1,.5,.9])[None,None]
        out.update(pinball=np.maximum(q*e,(q-1)*e).mean((0,2)).tolist(),
            picp80=((truth>=pred[:,:,0])&(truth<=pred[:,:,2])).mean(0).tolist(),mpiw80=(pred[:,:,2]-pred[:,:,0]).mean(0).tolist())
    return out


def prediction_frame(data,split,output,quantile):
    ids=output['ids'];truth=data['Y'][ids].astype(float);pred=output['prediction']
    frame=pd.DataFrame({'issue_time':pd.to_datetime(data['issue_ns'][ids],utc=True).astype(str),'split':split})
    for j,h in enumerate([10,20,30,60]):
        frame[f'y_{h}m']=truth[:,j];frame[f'prediction_{h}m']=pred[:,j,1] if quantile else pred[:,j]
        if quantile:
            for k,q in enumerate([10,50,90]):
                frame[f'q{q}_{h}m']=pred[:,j,k]
                for name,col in [('raw','pre_sort_q'),('base','base_q'),('delta_wm2','delta_before_gate_q')]:
                    if name in output:frame[f'{col}{q}_{h}m']=output[name][:,j,k]
                if 'delta_wm2' in output and 'alpha' in output:
                    frame[f'contribution_pre_sort_q{q}_{h}m']=output['alpha']*output['delta_wm2'][:,j,k]
                if 'base' in output:frame[f'correction_sorted_q{q}_{h}m']=pred[:,j,k]-output['base'][:,j,k]
        elif 'base' in output:
            frame[f'base_{h}m']=output['base'][:,j];frame[f'correction_{h}m']=pred[:,j]-output['base'][:,j]
            if 'delta_wm2' in output:frame[f'delta_before_gate_{h}m']=output['delta_wm2'][:,j]
            if 'delta_wm2' in output and 'alpha' in output:frame[f'contribution_pre_sort_{h}m']=output['alpha']*output['delta_wm2'][:,j]
            if 'raw' in output:frame[f'raw_prediction_{h}m']=output['raw'][:,j]
    if 'alpha' in output:frame['alpha']=output['alpha']
    return frame


@torch.no_grad()
def validation_loss(model,data,scalers,config,device):
    model.eval();total=0.;n=0
    ids=np.flatnonzero(data['split']=='validation')
    for x,y,r,image in make_loader(data,ids,scalers,config):
        x,y,r,image=x.to(device),y.to(device),r.to(device),image.to(device)
        o=model(x,image,r,scalers['r_mu'],scalers['r_std'])
        value=prediction_loss(o['prediction'],y,config['quantile'])*weights(r,scalers,config)
        total+=value.sum().item();n+=len(x)
    return total/n


def verify_completed(run_dir,config,dataset_id):
    run_dir=Path(run_dir);marker=run_dir/'fit_complete.json'
    if not marker.is_file():return False
    rec=json.loads(marker.read_text())
    if rec['config_hash']!=fingerprint(config) or rec['dataset_id']!=dataset_id:raise ValueError('Completed run identity mismatch')
    for filename,expected in rec['artifacts'].items():
        p=run_dir/filename
        if not p.is_file() or sha256_file(p)!=expected:raise ValueError('Missing/corrupt completed artifact: '+str(p))
    ck=load_checked(run_dir/'last.pt',expected_dataset=dataset_id,expected_config=config)
    load_checked(run_dir/'best.pt',expected_dataset=dataset_id,expected_config=config)
    if ck['epoch']<config['epochs'] and ck['bad_epochs']<config['patience']:raise ValueError('Completion marker on unfinished training')
    return True


def train_one(data,run_dir,config,device='cpu',pretrained=None,stop_after=None):
    """Fits only training/validation; intentionally never exports test/calibration."""
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
    if verify_completed(run_dir,config,data['_dataset_id']):
        print('SKIP VERIFIED',run_dir.name,flush=True);return json.loads((run_dir/'fit_complete.json').read_text())
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is required; no silent CPU fallback')
    scalers=fit_scalers(data,config['kind']);model=initialize(config,scalers,device,pretrained,data['_dataset_id'])
    initial_hash=state_digest(model.state_dict())
    frozen_hash=state_digest(model.num.state_dict()) if config['kind']=='gate' else None
    initializer={'model_sha256':initial_hash,'frozen_numeric_sha256':frozen_hash,'config_hash':fingerprint(config),
                 'pretrained_file_sha256':sha256_file(pretrained) if pretrained else None}
    p=run_dir/'initialization.json'
    if p.exists() and json.loads(p.read_text())!=initializer:raise ValueError('Initialization differs from original run; preserve and inspect environment')
    json_save(p,initializer)
    generator=torch.Generator().manual_seed(config['seed'])
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=config['lr'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=6)
    ids=np.flatnonzero(data['split']=='train');loader=make_loader(data,ids,scalers,config,generator,True)
    best=float('inf');bad=0;best_epoch=0;start=1;history=[]
    if (run_dir/'last.pt').is_file():
        ck=load_checked(run_dir/'last.pt',expected_dataset=data['_dataset_id'],expected_config=config)
        if fingerprint(ck['scalers'])!=fingerprint(scalers):raise ValueError('Resume scaler mismatch')
        model.load_state_dict(ck['model_state']);opt.load_state_dict(ck['optimizer_state']);scheduler.load_state_dict(ck['scheduler_state'])
        restore_rng(ck['rng_state'],generator)
        start=ck['epoch']+1;best=ck['best_validation_loss'];best_epoch=ck['best_epoch'];bad=ck['bad_epochs'];history=ck['history']
    json_save(run_dir/'config.json',{'scientific_config':config,'dataset_id':data['_dataset_id'],'scalers':scalers})
    began=time.monotonic()
    for epoch in range(start,config['epochs']+1):
        if bad>=config['patience']:break
        model.train();total=0.;n=0
        for x,y,r,image in loader:
            x,y,r,image=x.to(device),y.to(device),r.to(device),image.to(device)
            o=model(x,image,r,scalers['r_mu'],scalers['r_std'])
            main=prediction_loss(o['prediction'],y,config['quantile'])*weights(r,scalers,config)
            loss=main.mean()
            if config['kind']=='gate':loss=loss+config['gate_penalty']*o['alpha'].mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=main.sum().item();n+=len(x)
        vl=validation_loss(model,data,scalers,config,device)
        if not np.isfinite(vl):raise FloatingPointError('Nonfinite validation loss')
        scheduler.step(vl);improved=vl<best-config['min_delta']
        if improved:best=vl;best_epoch=epoch;bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_main_loss':total/n,'validation_main_loss':vl,'lr':opt.param_groups[0]['lr']})
        payload=make_payload(model,opt,scheduler,generator,epoch=epoch,best_epoch=best_epoch,best_val=best,bad_epochs=bad,
            config=config,dataset_id=data['_dataset_id'],scalers=scalers,history=history)
        atomic_save(run_dir/'last.pt',payload)
        if improved:atomic_save(run_dir/'best.pt',payload)
        pd.DataFrame(history).to_csv(run_dir/'history.csv',index=False)
        print(run_dir.name,'epoch',epoch,'val',round(vl,6),'best',best_epoch,'bad',bad,flush=True)
        if stop_after is not None and epoch>=stop_after:break
    # An intentional interrupted test must not mark an incomplete fit complete.
    if history[-1]['epoch']<config['epochs'] and bad<config['patience']:
        return {'status':'interrupted','epoch':history[-1]['epoch']}
    bestck=load_checked(run_dir/'best.pt',expected_dataset=data['_dataset_id'],expected_config=config)
    model.load_state_dict(bestck['model_state']);model.eval()
    if config['kind']=='gate' and state_digest(model.num.state_dict())!=frozen_hash:raise AssertionError('Frozen numerical weights changed')
    a=predict(model,data,'validation',scalers,config,device)
    fresh=build(config).to(device)
    if config['kind']=='gate':fresh.freeze_numeric()
    fresh.load_state_dict(bestck['model_state']);fresh.eval()
    b=predict(fresh,data,'validation',scalers,config,device)
    diff=float(abs(a['prediction']-b['prediction']).max())
    if diff>1e-6:raise AssertionError('Reload prediction discrepancy')
    prediction_frame(data,'validation',a,config['quantile']).to_csv(run_dir/'predictions_validation.csv',index=False)
    metrics=metric_dict(data['Y'][a['ids']].astype(float),a['prediction'],config['quantile'])
    rec={'status':'fit_complete_validation_only','config_hash':fingerprint(config),'dataset_id':data['_dataset_id'],
         'best_epoch':best_epoch,'epochs_completed':history[-1]['epoch'],'best_validation_loss':best,
         'reload_max_abs_diff_wm2':diff,'parameters':sum(p.numel() for p in model.parameters()),
         'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
         'validation_metrics':metrics,'elapsed_seconds_this_invocation':time.monotonic()-began,
         'initialization':initializer,'artifacts':{}}
    for name in ['best.pt','last.pt','best.pt.sha256','last.pt.sha256','config.json','history.csv','initialization.json','predictions_validation.csv']:
        rec['artifacts'][name]=sha256_file(run_dir/name)
    json_save(run_dir/'fit_complete.json',rec)
    del model,fresh
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return rec
