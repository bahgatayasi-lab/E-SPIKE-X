
"""Descriptive paired whole-day bootstrap. Fixed fitted seeds, not an ensemble."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from audit_v06_exports import H,arrays

def paired_ci(a,b,truth,times,metric="rmse",B=10000,seed=20261109):
    # a,b: (seed,sample,horizon) or (seed,sample,horizon,quantile).
    # This resamples observed days jointly for every method/seed.
    # It does not quantify uncertainty from new sites, unseen seasons or seed populations.
    day=pd.DatetimeIndex(pd.to_datetime(times,utc=True)).tz_convert('Etc/GMT+7').strftime('%Y-%m-%d')
    labels,ix=np.unique(day,return_inverse=True);D=len(labels)
    counts=np.bincount(ix);rng=np.random.default_rng(seed)
    W=rng.multinomial(D,np.full(D,1/D),size=B);denom=W@counts
    def terms(p):
        if metric=="rmse": return (p-truth[None])**2
        if metric=="mae": return abs(p-truth[None])
        if metric=="pinball":
            e=truth[None,:,:,None]-p;q=np.array([.1,.5,.9])[None,None,None]
            return np.maximum(q*e,(q-1)*e).mean(-1)
        if metric=="coverage": return ((truth[None]>=p[:,:,:,0])&(truth[None]<=p[:,:,:,-1])).astype(float)
        if metric=="interval_score":
            lo=p[:,:,:,0];hi=p[:,:,:,-1]
            return hi-lo+10*np.maximum(lo-truth[None],0)+10*np.maximum(truth[None]-hi,0)
        raise ValueError(metric)
    def resample(p):
        t=terms(p);sums=np.stack([t[:,ix==j].sum(1) for j in range(D)],axis=1)
        m=np.einsum('bd,sdh->bsh',W,sums,optimize=True)/denom[:,None,None]
        whole=t.mean(1)
        if metric=="rmse":m=np.sqrt(m);whole=np.sqrt(whole)
        return m.mean(1),whole.mean(0)
    ra,pa=resample(a);rb,pb=resample(b);dist=ra-rb;obs=pa-pb
    low,high=np.quantile(dist,[.025,.975],axis=0)
    # Bonferroni four-horizon intervals, within this specified pair and metric only.
    flo,fhi=np.quantile(dist,[.00625,.99375],axis=0)
    return [dict(horizon_min=h,difference=float(obs[j]),ci95_low=float(low[j]),ci95_high=float(high[j]),
                 four_horizon_bonferroni_low=float(flo[j]),four_horizon_bonferroni_high=float(fhi[j]),
                 days=D,replicates=B,metric=metric) for j,h in enumerate(H)]

def run(ev,old,out):
    ev,old,out=map(Path,[ev,old,out]);out.mkdir(exist_ok=True,parents=True)
    labels={
      "WA-CNN-adapted":(ev,"wacnn_adapted_lr0.0003_seed"),
      "TMMF-adapted":(ev,"tmmf_adapted_lr0.001_seed"),
      "gate_lambda0":(ev,"frozen_quantile_penalty0_seed"),
      "gate_lambda0.1":(ev,"frozen_quantile_penalty0.1_seed"),
      "CNN_RGB":(old,"image_direct_fusion_cnn_rgb_ghi_cloud_point_seed"),
      "SNN_gated":(old,"image_residual_gated_snn_events_ghi_cloud_point_seed"),
      "numeric":(old,"image_numeric_snn_events_ghi_cloud_point_seed")}
    cache={};tr=None;times=None;rows=[]
    for split in ["validation","test"]:
        cache={}
        for label,(base,prefix) in labels.items():
            frames=[pd.read_csv(base/"runs"/f"{prefix}{s}"/f"predictions_{split}.csv") for s in [0,1,2]]
            quant="q10_10m" in frames[0]
            ar=[arrays(f,quant) for f in frames]
            if tr is None or len(tr)!=len(ar[0][0]):
                tr=ar[0][0];times=pd.to_datetime(frames[0].issue_time,utc=True)
            for f,(y,p) in zip(frames,ar):
                assert np.array_equal(y.astype(np.float32),tr.astype(np.float32))
                assert np.array_equal(pd.to_datetime(f.issue_time,utc=True).astype("int64"),times.astype("int64"))
            predictions=np.stack([p for _,p in ar])
            cache[label]={"median":predictions[:,:,:,1] if quant else predictions,"q":predictions if quant else None}
        for left,right in [("WA-CNN-adapted","CNN_RGB"),("TMMF-adapted","SNN_gated"),
                           ("WA-CNN-adapted","SNN_gated"),("gate_lambda0","gate_lambda0.1")]:
            for metric in (["rmse","pinball","coverage"] if left=="gate_lambda0" else ["rmse"]):
                key="median" if metric=="rmse" else "q"
                vals=paired_ci(cache[left][key],cache[right][key],tr,times,metric=metric)
                rows.extend([dict(left=left,right=right,split=split,**r) for r in vals])
        if split=="test":
            cal={}
            for label in ["gate_lambda0","gate_lambda0.1"]:
                base,prefix=labels[label];qs=[]
                for seed in [0,1,2]:
                    f=pd.read_csv(base/"runs"/f"{prefix}{seed}"/"test_calibrated_intervals.csv")
                    qs.append(np.stack([f[[f"lower_{h}m",f"upper_{h}m"]].to_numpy(float) for h in H],1))
                cal[label]=np.stack(qs)
            for metric in ["coverage","interval_score"]:
                vals=paired_ci(cal["gate_lambda0"],cal["gate_lambda0.1"],tr,times,metric)
                rows.extend([dict(left="gate_lambda0_calibrated",right="gate_lambda0.1_calibrated",split=split,**r) for r in vals])
    frame=pd.DataFrame(rows);frame.to_csv(out/"paired_day_bootstrap.csv",index=False)
    return frame
