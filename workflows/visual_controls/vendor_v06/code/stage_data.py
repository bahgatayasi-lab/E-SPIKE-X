"""Immutable common cohort, deterministic solar features and causal flow cache."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
LEGACY=Path(__file__).resolve().parents[1]/'legacy_v03'
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
from checkpoints import sha256_file, fingerprint
from solar_reference import clear_ghi

EXPECTED_DATASET='27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581'
EXPECTED_COUNTS={'train':5720,'validation':613,'calibration':651,'test':971}
FEATURES=['BRBG_cloud','CDOC_cloud','CDOC_thick','CDOC_thin','x_ghi_0m','x_ghi_10m','x_ghi_20m','x_ghi_30m','x_ghi_60m']
FLOW_PARAMS={'pyr_scale':.5,'levels':3,'winsize':15,'iterations':3,'poly_n':5,'poly_sigma':1.2,'flags':0}

def json_save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.writing')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def load_common(path,strict=True):
    path=Path(path);digest=sha256_file(path)
    if strict and digest!=EXPECTED_DATASET:raise ValueError('Common-cohort SHA256 differs; do not silently use another dataset')
    with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    required={'X','Y','R','split','issue_ns','feature_names','horizons','frames_gray','frames_rgb','window_indices','frame_ns'}
    if not required.issubset(data):raise ValueError('Incomplete image-matched NPZ')
    if data['feature_names'].tolist()!=FEATURES:raise ValueError('Feature order differs')
    if data['horizons'].tolist()!=[10,20,30,60]:raise ValueError('Target horizons differ')
    counts={s:int((data['split']==s).sum()) for s in EXPECTED_COUNTS}
    if strict and counts!=EXPECTED_COUNTS:raise ValueError('Split counts differ')
    if not np.isfinite(data['X']).all() or not np.isfinite(data['Y']).all():raise ValueError('Nonfinite numeric data')
    ix=data['window_indices']
    if ix.ndim!=2 or ix.shape[1]!=10 or ix.min()<0 or ix.max()>=len(data['frame_ns']):raise ValueError('Invalid image window')
    times=data['frame_ns'][ix]
    if not np.all(np.diff(times,axis=1)==600_000_000_000):raise ValueError('Window has non-exact ten-minute spacing')
    if not np.array_equal(times[:,-1],data['issue_ns']):raise ValueError('Image issue times differ')
    if np.unique(data['issue_ns']).size!=len(data['issue_ns']):raise ValueError('Duplicate issue times')
    data['_dataset_id']=digest
    # Five available lag points, not an invented regularly sampled 9-point GHI series.
    lags=np.array([60,30,20,10,0],dtype=np.int64)*60_000_000_000
    ti=data['issue_ns'][:,None]-lags[None]
    data['_clear_history']=(clear_ghi(pd.to_datetime(ti.ravel(),utc=True)).reshape(-1,5)/1200.).astype(np.float32)
    return data

def prepare_flow(data,out):
    import cv2
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    marker=out/'flow_manifest.json';archive=out/'flow_pairs.npz'
    identity={'dataset_sha256':data['_dataset_id'],'opencv_version':cv2.__version__,
              'parameters':FLOW_PARAMS,'gray_source':'existing 64x64 uint8 cache; no fisheye correction',
              'flow_scale':'divide x/y displacement by image width 64',
              'preparation_code_sha256':sha256_file(__file__)}
    if marker.exists():
        m=json.loads(marker.read_text())
        if m['identity']!=identity:raise ValueError('Flow identity mismatch; use a new output folder')
        if not archive.is_file() or sha256_file(archive)!=m['cache_sha256']:raise ValueError('Flow cache corrupt')
        return m
    windows=data['window_indices'];pairs=np.stack([windows[:,:-1].ravel(),windows[:,1:].ravel()],axis=1)
    unique,inverse=np.unique(pairs,axis=0,return_inverse=True)
    flow=np.empty((len(unique),2,64,64),np.float32)
    for j,(a,b) in enumerate(unique):
        if int(data['frame_ns'][b]-data['frame_ns'][a])!=600_000_000_000:raise ValueError('Noncausal flow pair')
        value=cv2.calcOpticalFlowFarneback(data['frames_gray'][a],data['frames_gray'][b],None,**FLOW_PARAMS)
        flow[j]=np.moveaxis(value,-1,0)/64.
        if j%1000==0:print(f'FLOW {j}/{len(unique)}',flush=True)
    if not np.isfinite(flow).all():raise ValueError('Nonfinite flow')
    tmp=archive.with_name('flow_pairs.writing.npz')
    np.savez_compressed(tmp,flow=flow,pairs=unique,indices=inverse.reshape(len(windows),9))
    os.replace(tmp,archive)
    result={'identity':identity,'pair_count':len(unique),'cache_sha256':sha256_file(archive),
            'sample_count':len(windows),'status':'complete'}
    json_save(marker,result);return result

def attach_flow(data,folder):
    folder=Path(folder);manifest=json.loads((folder/'flow_manifest.json').read_text())
    if manifest['identity']['dataset_sha256']!=data['_dataset_id']:raise ValueError('Flow dataset mismatch')
    p=folder/'flow_pairs.npz'
    if sha256_file(p)!=manifest['cache_sha256']:raise ValueError('Flow checksum mismatch')
    with np.load(p,allow_pickle=False) as z:
        data['_flow']=z['flow'];data['_flow_ix']=z['indices']
    data['_flow_sha256']=manifest['cache_sha256']

def fit_scalers(data,kind):
    tr=np.flatnonzero(data['split']=='train')
    x=data['X'][tr];y=data['Y'][tr];r=data['R'][tr]
    out={'y_mean':y.mean(0).tolist(),'y_std':np.maximum(y.std(0),1e-6).tolist(),
         'x_mean':x.mean(0).tolist(),'x_std':np.maximum(x.std(0),1e-6).tolist(),
         'r_mu':float(r.mean()),'r_std':float(max(r.std(),1e-6)),
         'feature_names':FEATURES,'fit_split':'train'}
    if kind=='tmmf_adapted':
        c=data['_clear_history'][tr];out.update(clear_mean=c.mean(0).tolist(),clear_std=np.maximum(c.std(0),1e-6).tolist())
    return out

class StageDataset(Dataset):
    def __init__(self,data,ids,scalers,kind):
        self.data=data;self.ids=np.asarray(ids);self.scalers=scalers;self.kind=kind
        self.ym=np.asarray(scalers['y_mean'],np.float32);self.ys=np.asarray(scalers['y_std'],np.float32)
    def __len__(self):return len(self.ids)
    def __getitem__(self,k):
        j=int(self.ids[k]);d=self.data;ix=d['window_indices'][j];x=d['X'][j].astype(np.float32)
        if self.kind=='wacnn_adapted':
            image=d['frames_rgb'][ix[-1]].astype(np.float32)/255.
        elif self.kind=='tmmf_adapted':
            image=d['_flow'][d['_flow_ix'][j]];x=np.concatenate([x,d['_clear_history'][j]])
        elif self.kind=='gate':
            f=d['frames_gray'][ix].astype(np.float32)/255.;change=np.diff(f,axis=0)
            image=np.stack([change>.08,change<-.08],axis=1).astype(np.float32)
        else:raise ValueError('Unknown dataset kind')
        return torch.from_numpy(x),torch.from_numpy(((d['Y'][j]-self.ym)/self.ys).astype(np.float32)),torch.tensor(d['R'][j],dtype=torch.float32),torch.from_numpy(np.array(image,copy=True))

def make_loader(data,ids,scalers,config,generator=None,shuffle=False):
    return DataLoader(StageDataset(data,ids,scalers,config['kind']),batch_size=config['batch_size'],
                      shuffle=shuffle,generator=generator,num_workers=0)
