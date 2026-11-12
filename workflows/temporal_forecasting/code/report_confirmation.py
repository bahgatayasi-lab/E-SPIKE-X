"""Reporting is gated on complete June and July frozen inference. Never selects models."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
from common import *
from validation_core import persistence,smart_persistence

def get_arrays(frame):
    y=frame[[f'y_{h}m' for h in H]].to_numpy(float)
    p=frame[[f'prediction_{h}m' for h in H]].to_numpy(float)
    q=np.stack([frame[[f'q{qq}_{h}m' for qq in Q]].to_numpy(float) for h in H],axis=1) if 'q10_10m' in frame else None
    if not all(np.isfinite(a).all() for a in [y,p]+([q] if q is not None else [])):raise ValueError('Nonfinite exported prediction')
    if q is not None and (np.diff(q,axis=2)<0).any():raise ValueError('Quantile order violation')
    return y,p,q

def scores(y,p,q=None,intervals=None):
    e=p-y;out={'rmse':np.sqrt((e*e).mean(0)),'mae':abs(e).mean(0),'bias':e.mean(0)}
    if q is not None:
        er=y[:,:,None]-q;levels=np.array([.1,.5,.9])[None,None,:]
        out['pinball']=np.maximum(levels*er,(levels-1)*er).mean((0,2))
        for prefix,lo,hi in [('raw',q[:,:,0],q[:,:,2])]+([('frozen_calibrated',intervals[0],intervals[1])] if intervals is not None else []):
            out[prefix+'_coverage80']=((y>=lo)&(y<=hi)).mean(0);out[prefix+'_width80']=(hi-lo).mean(0)
            out[prefix+'_interval_score80']=(hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)).mean(0)
    return out

def boot_difference(y,a,b,dates,months,repetitions=10000,seed=20261111):
    """Mean of seed-specific RMSE differences, paired within day; month-stratified pooling."""
    y=np.asarray(y);a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=y.shape:raise ValueError('Expected seed,sample,horizon arrays')
    days,group=np.unique(np.asarray(dates),return_inverse=True);n=len(days);counts=np.bincount(group).astype(float)
    if n<2:raise ValueError('At least two observed days needed')
    sums=[]
    for p in [a,b]:
        e=(p-y[None])**2
        sums.append(np.stack([[np.bincount(group,weights=e[k,:,h],minlength=n) for h in range(4)] for k in range(len(p))]))
    daymonth=np.array([np.asarray(months)[np.flatnonzero(group==j)[0]] for j in range(n)])
    rng=np.random.default_rng(seed);weights=np.zeros((repetitions,n),float)
    for month in np.unique(daymonth):
        ix=np.flatnonzero(daymonth==month)
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=repetitions)
    den=weights@counts
    draw=[]
    for s in sums:draw.append(np.sqrt(np.einsum('bd,shd->bsh',weights,s)/den[:,None,None]).mean(1))
    delta=draw[0]-draw[1];point=(np.sqrt(((a-y[None])**2).mean(1))-np.sqrt(((b-y[None])**2).mean(1))).mean(0)
    out=[]
    for j,h in enumerate(H):
        ci=np.quantile(delta[:,j],[.025,.975]);adjusted=np.quantile(delta[:,j],[.05/(2*16),1-.05/(2*16)])
        out.append({'horizon_min':h,'rmse_difference':float(point[j]),'ci95_low':float(ci[0]),'ci95_high':float(ci[1]),
            'sixteen_comparison_low':float(adjusted[0]),'sixteen_comparison_high':float(adjusted[1]),'days':n,'replicates':repetitions})
    return out

def report(out):
    out=Path(out);complete=read_json(out/'audit/inference_complete.json');verify_files(out,complete['artifacts'])
    reports=out/'reports';reports.mkdir(exist_ok=True)
    source_by_month={};rows=[];dayrows=[];cirows=[]
    for month in MONTHS:
        d=load_npz(out/f'data/common_{month}.npz');ids=d['issue_ns'];y=d['Y'].astype(float)
        current=(d['X'][:,4].astype(float)*1200.)
        # The exact current value is retained in the tabular manifest, not reconstructed from rounded float32 X.
        manifest=pd.read_csv(out/f'data/manifest_{month}.csv.gz',float_precision='round_trip');current=manifest.x_ghi_0m.to_numpy(float)
        if not np.array_equal(pd.DatetimeIndex(pd.to_datetime(manifest.issue_time,utc=True)).as_unit('ns').asi8,ids):raise ValueError('Manifest order differs')
        for name,pred in [('persistence',persistence(current)),('smart_persistence',smart_persistence(current,d['clear_now'],d['clear_future'],min_clear=20.))]:
            f=pd.DataFrame({'issue_time':pd.to_datetime(ids,utc=True).astype(str)})
            for j,h in enumerate(H):f[f'y_{h}m']=y[:,j];f[f'prediction_{h}m']=pred[:,j]
            dest=out/'baselines'/month;dest.mkdir(parents=True,exist_ok=True);f.to_csv(dest/f'{name}.csv',index=False)
        source_by_month[month]={}
        items=panel()+[dict(family=n,seed=-1,run=n,source='baseline') for n in ['persistence','smart_persistence']]
        for item in items:
            if item['source']=='baseline':f=pd.read_csv(out/'baselines'/month/f'{item["run"]}.csv',float_precision='round_trip');intervals=None
            else:
                dest=out/'predictions'/month/item['run'];rec=read_json(dest/'complete.json');verify_files(dest,rec['artifacts'])
                f=pd.read_csv(dest/'predictions.csv',float_precision='round_trip');intervals=None
                if (dest/'frozen_intervals.csv').exists():
                    z=pd.read_csv(dest/'frozen_intervals.csv',float_precision='round_trip')
                    if not np.array_equal(z.issue_time,f.issue_time):raise ValueError('Interval times differ')
                    intervals=(z[[f'lower80_{h}m' for h in H]].to_numpy(float),z[[f'upper80_{h}m' for h in H]].to_numpy(float))
            if not np.array_equal(pd.DatetimeIndex(pd.to_datetime(f.issue_time,utc=True)).as_unit('ns').asi8,ids):raise ValueError('Prediction times differ')
            truth,p,q=get_arrays(f)
            if not np.array_equal(truth,y):raise ValueError('Prediction target mismatch')
            allscores=scores(y,p,q,intervals)
            for j,h in enumerate(H):
                r={'month':month,'family':item['family'],'seed':item['seed'],'horizon_min':h,'n':len(y)}
                r.update({k:float(v[j]) for k,v in allscores.items()});rows.append(r)
            days=pd.DatetimeIndex(pd.to_datetime(f.issue_time,utc=True)).tz_convert(TZ).strftime('%Y-%m-%d').to_numpy()
            for day in np.unique(days):
                ix=days==day;s=scores(y[ix],p[ix],q[ix] if q is not None else None,tuple(v[ix] for v in intervals) if intervals is not None else None)
                for j,h in enumerate(H):
                    r={'month':month,'day':day,'family':item['family'],'seed':item['seed'],'horizon_min':h,'n':int(ix.sum())};r.update({k:float(v[j]) for k,v in s.items()});dayrows.append(r)
            source_by_month[month].setdefault(item['family'],[]).append({'seed':item['seed'],'p':p,'y':y,'q':q,'intervals':intervals,'dates':days})
    # Pooled metrics use pooled samples, not the arithmetic mean of two monthly RMSEs.
    for family in source_by_month[MONTHS[0]]:
        for i in range(len(source_by_month[MONTHS[0]][family])):
            parts=[source_by_month[m][family][i] for m in MONTHS];y=np.concatenate([x['y'] for x in parts]);p=np.concatenate([x['p'] for x in parts])
            q=np.concatenate([x['q'] for x in parts]) if parts[0]['q'] is not None else None
            intervals=tuple(np.concatenate([x['intervals'][j] for x in parts]) for j in range(2)) if parts[0]['intervals'] is not None else None
            s=scores(y,p,q,intervals)
            for j,h in enumerate(H):
                r={'month':'pooled','family':family,'seed':parts[0]['seed'],'horizon_min':h,'n':len(y)};r.update({k:float(v[j]) for k,v in s.items()});rows.append(r)
    for scope in MONTHS+['pooled']:
        selected=MONTHS if scope=='pooled' else [scope]
        for a,b in scientific_plan()['primary_rmse_contrasts']:
            aa=np.stack([np.concatenate([source_by_month[m][a][k]['p'] for m in selected]) for k in range(3)])
            bb=np.stack([np.concatenate([source_by_month[m][b][k]['p'] for m in selected]) for k in range(3)])
            y=np.concatenate([source_by_month[m][a][0]['y'] for m in selected]);days=np.concatenate([source_by_month[m][a][0]['dates'] for m in selected]);months=np.concatenate([np.repeat(m,len(source_by_month[m][a][0]['y'])) for m in selected])
            for r in boot_difference(y,aa,bb,days,months):r.update(scope=scope,comparison=a+' minus '+b);cirows.append(r)
    df=pd.DataFrame(rows);df.to_csv(reports/'metrics_by_model_seed.csv',index=False)
    pd.DataFrame(dayrows).to_csv(reports/'daily_metrics.csv',index=False);pd.DataFrame(cirows).to_csv(reports/'predeclared_rmse_contrasts.csv',index=False)
    numeric=[c for c in df if c not in ['month','family','seed','horizon_min','n']]
    summary=df.groupby(['month','family','horizon_min'])[numeric].agg(['mean','std']).reset_index();summary.to_csv(reports/'family_summary.csv',index=False)
    count=96
    rec={'status':'complete','new_month_model_evaluations':count,'baseline_month_evaluations':4,'new_training_runs':0,
         'primary_month':'2026-06','replication_month':'2026-07','scope':'Same-site temporal transfer; author-attested unused data; not cross-site validation',
         'statistical_caution':'Day-cluster intervals remain sensitive to between-day dependence; 16-comparison adjustment is restricted to declared RMSE contrasts per month',
         'artifacts':{str(p.relative_to(out)):digest(p) for p in reports.glob('*.csv')}}
    atomic_json(out/'audit/completion.json',rec);return rec
