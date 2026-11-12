
"""Independent arithmetic/provenance audit of v0.6 exports. No training or source writes."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd

H=[10,20,30,60]; Q=[10,50,90]
EXPECTED='27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581'
COUNTS={'validation':613,'calibration':651,'test':971}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def arrays(df,quantile):
    y=df[[f'y_{h}m' for h in H]].to_numpy(float)
    if quantile:p=np.stack([df[[f'q{q}_{h}m' for q in Q]].to_numpy(float) for h in H],1)
    else:p=df[[f'prediction_{h}m' for h in H]].to_numpy(float)
    return y,p
def metrics(y,p,quantile):
    med=p[:,:,1] if quantile else p;e=med-y
    out={'n':len(y),'rmse':np.sqrt(np.mean(e*e,0)),'mae':np.mean(abs(e),0),'bias':np.mean(e,0)}
    if quantile:
        delta=y[:,:,None]-p;q=np.array([.1,.5,.9])[None,None,:]
        out.update(pinball=np.maximum(q*delta,(q-1)*delta).mean((0,2)),
                   picp80=((y>=p[:,:,0])&(y<=p[:,:,2])).mean(0),mpiw80=(p[:,:,2]-p[:,:,0]).mean(0))
    return out

def audit(evidence,code,out,old=None):
    evidence,code,out=map(Path,[evidence,code,out]);out.mkdir(parents=True,exist_ok=True)
    checks=[];scalars=[];allrows=[];frames={};ref={};decompositions=[];calrows=[]
    def ck(name,ok,detail=''):
        checks.append({'check':name,'passed':bool(ok),'detail':str(detail)})
        if not ok:raise AssertionError(f'{name}: {detail}')
    def near(name,a,b,tol=1e-6):
        a,b=np.asarray(a,float),np.asarray(b,float)
        ck(name+'/shape',a.shape==b.shape)
        diff=abs(a-b)
        ck(name,np.isfinite(a).all() and np.isfinite(b).all() and np.all(diff<=tol),
           f'max_abs={diff.max() if diff.size else 0:.12g}; tolerance={tol}')
        scalars.append({'check':name,'values':int(a.size),'max_abs_difference':float(diff.max()) if diff.size else 0.,'tolerance':tol})
    declared=read(evidence/'audit/declaration.json');selection=read(evidence/'audit/selection.json')
    end=read(evidence/'audit/evaluation_complete.json')
    ck('declared_runs',len(declared['runs'])==18)
    ck('dataset',declared['dataset_id']==EXPECTED)
    ck('selection_identity',selection['declaration_hash']==fp(declared))
    ck('evaluation_identity',end['selection_hash']==fp(selection))
    ck('counts',end['fits_completed']==18 and end['evaluated_runs']==12 and end['status']=='complete')
    ck('selection_split',selection['selection_split']=='validation')
    selected=set(selection['selected_runs']);candidate_scores=[]
    for item in declared['runs']:
        name=item['run'];rd=evidence/'runs'/name;c=read(rd/'config.json')
        fit=read(rd/'fit_complete.json');cfg=c['scientific_config']
        ck(name+'/configuration',cfg==item['config'] and fp(cfg)==fit['config_hash'])
        ck(name+'/dataset',c['dataset_id']==fit['dataset_id']==EXPECTED)
        near(name+'/runtime_reload_report',[fit['reload_max_abs_diff_wm2']],[0])
        for filename,digest in cfg['implementation_hashes'].items():
            path=code/filename if filename.startswith('legacy_v03/') else code/'code'/filename
            ck(name+'/code/'+filename,sha(path)==digest)
        for filename,digest in fit['artifacts'].items():
            path=rd/filename
            if filename.endswith('.pt'): # Archive deliberately omits checkpoint binaries.
                ck(name+'/declared_checkpoint/'+filename,(rd/(filename+'.sha256')).read_text().strip()==digest)
            else:ck(name+'/artifact/'+filename,sha(path)==digest)
        history=pd.read_csv(rd/'history.csv')
        ck(name+'/epoch_sequence',history.epoch.tolist()==list(range(1,len(history)+1)))
        best=float('inf');bad=0;be=0
        for row in history.itertuples():
            if row.validation_main_loss<best-cfg['min_delta']:best=row.validation_main_loss;be=row.epoch;bad=0
            else:bad+=1
        ck(name+'/stopping',len(history)==fit['epochs_completed'] and be==fit['best_epoch'] and (len(history)==cfg['epochs'] or bad>=cfg['patience']))
        near(name+'/best_loss',[best],[fit['best_validation_loss']],1e-10)
        splits=['validation','calibration','test'] if name in selected else ['validation']
        if name not in selected:ck(name+'/nonselected_no_test',not (rd/'predictions_test.csv').exists())
        evaluation=read(rd/'evaluation.json') if name in selected else None
        if evaluation:
            ck(name+'/selection_link',evaluation['selection_hash']==fp(selection))
            ck(name+'/checkpoint_link',evaluation['best_checkpoint_sha256']==fit['artifacts']['best.pt'])
        for split in splits:
            df=pd.read_csv(rd/f'predictions_{split}.csv');frames[name,split]=df
            ck(name+'/'+split+'/count',len(df)==COUNTS[split] and df.split.eq(split).all())
            ts=pd.to_datetime(df.issue_time,utc=True).astype('int64').to_numpy(); y,p=arrays(df,cfg['quantile'])
            ck(name+'/'+split+'/finite',np.isfinite(p).all() and np.isfinite(y).all())
            ck(name+'/'+split+'/times',len(np.unique(ts))==len(ts) and np.all(np.diff(ts)>0))
            if split not in ref:ref[split]=(ts,y)
            else:
                ck(name+'/'+split+'/common_timestamps',np.array_equal(ts,ref[split][0]))
                near(name+'/'+split+'/common_targets',y,ref[split][1],1e-8)
            met=metrics(y,p,cfg['quantile'])
            target=fit['validation_metrics'] if split=='validation' else evaluation['metrics'][split]
            for k,v in met.items():
                if k=='n':ck(name+'/'+split+'/metric_n',v==target[k]);continue
                near(name+'/'+split+'/'+k,v,target[k])
                if split=='validation' and evaluation:near(name+'/'+split+'/evaluation_'+k,v,evaluation['metrics'][split][k])
            for j,h in enumerate(H):
                allrows.append(dict(run=name,family=cfg['family'],seed=cfg['seed'],split=split,horizon_min=h,
                                    **{k:float(v[j]) for k,v in met.items() if k!='n'}))
            if cfg['quantile']:
                ck(name+'/'+split+'/quantile_order',np.all(np.diff(p,axis=2)>=-1e-8))
                near(name+'/'+split+'/median_column',p[:,:,1],df[[f'prediction_{h}m' for h in H]],1e-8)
                a=df.alpha.to_numpy(float)
                ck(name+'/'+split+'/alpha_bounds',np.all((a>=0)&(a<=1)))
                if evaluation:
                    near(name+'/'+split+'/mean_gate',[a.mean()],[evaluation['gate'][split]['mean']],1e-7)
                    near(name+'/'+split+'/closed_gate',[(a<1e-4).mean()],[evaluation['gate'][split]['fraction_lt_1e4']],1e-12)
                for j,h in enumerate(H):
                    raw=df[[f'pre_sort_q{q}_{h}m' for q in Q]].to_numpy(float)
                    base=df[[f'base_q{q}_{h}m' for q in Q]].to_numpy(float)
                    delta=df[[f'delta_before_gate_q{q}_{h}m' for q in Q]].to_numpy(float)
                    contrib=df[[f'contribution_pre_sort_q{q}_{h}m' for q in Q]].to_numpy(float)
                    correction=df[[f'correction_sorted_q{q}_{h}m' for q in Q]].to_numpy(float)
                    near(name+'/'+split+f'/gate_product_{h}',contrib,a[:,None]*delta,.001)
                    near(name+'/'+split+f'/raw_sum_{h}',raw,base+contrib,.001)
                    near(name+'/'+split+f'/sort_{h}',p[:,j,:],np.sort(raw,1),.001)
                    near(name+'/'+split+f'/sorted_correction_{h}',correction,p[:,j,:]-base,.001)
                    decompositions.append(dict(run=name,split=split,horizon_min=h,mean_alpha=a.mean(),
                        mean_abs_median_correction=np.mean(abs(correction[:,1])),
                        raw_crossing_fraction=np.any(np.diff(raw,axis=1)<0,axis=1).mean(),
                        median_helpful_fraction=(abs(p[:,j,1]-y[:,j])<abs(base[:,1]-y[:,j])-.001).mean()))
        if cfg['kind']!='gate':
            score=float(np.mean(fit['validation_metrics']['rmse']))
            candidate_scores.append(dict(run=name,family=cfg['family'],lr=cfg['lr'],seed=cfg['seed'],score=score))
        else:
            yc,pc=arrays(frames[name,'calibration'],True);yt,pt=arrays(frames[name,'test'],True)
            scores=np.maximum.reduce([pc[:,:,0]-yc,yc-pc[:,:,2],np.zeros_like(yc)])
            rank=math.ceil((len(yc)+1)*.8);q=np.partition(scores,rank-1,axis=0)[rank-1]
            cal=evaluation['calibration'];ck(name+'/calibration_partition',cal['fit_split']=='calibration' and cal['n']==651 and cal['order_statistic_rank']==rank)
            near(name+'/calibration_expansion',q,cal['expansion_wm2'])
            lo=pt[:,:,0]-q;hi=pt[:,:,2]+q;coverage=((yt>=lo)&(yt<=hi)).mean(0)
            width=hi-lo;interval=width+10*np.maximum(lo-yt,0)+10*np.maximum(yt-hi,0)
            for key,val in [('test_picp80',coverage),('test_width',width.mean(0)),('test_interval_score80',interval.mean(0))]:
                near(name+'/'+key,val,cal[key])
            cf=pd.read_csv(rd/'test_calibrated_intervals.csv')
            ck(name+'/calibrated_times',np.array_equal(pd.to_datetime(cf.issue_time,utc=True).astype('int64'),ref['test'][0]))
            near(name+'/calibrated_lower',lo,cf[[f'lower_{h}m' for h in H]])
            near(name+'/calibrated_upper',hi,cf[[f'upper_{h}m' for h in H]])
            for j,h in enumerate(H):
                calrows.append(dict(run=name,family=cfg['family'],seed=cfg['seed'],horizon_min=h,expansion=q[j],
                                    coverage=coverage[j],width=width[:,j].mean(),interval_score=interval[:,j].mean()))
    candidates=pd.DataFrame(candidate_scores)
    for family,grp in candidates.groupby('family'):
        winner=grp.groupby('lr').score.mean().reset_index().sort_values(['score','lr']).iloc[0]
        ck(family+'/validation_selection',float(winner.lr)==selection['choices'][family])
    for candidate in selection['candidates']:
        row=candidates[candidates.run==candidate['run']].iloc[0]
        near(candidate['run']+'/selection_score',[row.score],[candidate['score']],1e-8)
        ck(candidate['run']+'/selected_val_hash',sha(evidence/'runs'/candidate['run']/'predictions_validation.csv')==candidate['validation_csv_sha256'])
    for seed in [0,1,2]:
        n0=f'frozen_quantile_penalty0_seed{seed}';n1=f'frozen_quantile_penalty0.1_seed{seed}'
        i0=read(evidence/'runs'/n0/'initialization.json');i1=read(evidence/'runs'/n1/'initialization.json')
        for key in ['model_sha256','frozen_numeric_sha256','pretrained_file_sha256']:
            ck(f'pair{seed}/'+key,i0[key]==i1[key])
        c0=read(evidence/'runs'/n0/'config.json')['scientific_config'];c1=read(evidence/'runs'/n1/'config.json')['scientific_config']
        ck(f'pair{seed}/only_lambda',{k for k in c0 if c0[k]!=c1[k]}=={'gate_penalty','family'})
    # Historical comparator timestamps and targets: no post-hoc cohort change.
    if old:
        old=Path(old)
        for name in ['image_direct_fusion_cnn_rgb_ghi_cloud_point',
                     'image_residual_gated_snn_events_ghi_cloud_point']:
            for seed in [0,1,2]:
                df=pd.read_csv(old/'runs'/f'{name}_seed{seed}'/'predictions_test.csv')
                ck(f'{name}/{seed}/historical_time',np.array_equal(pd.to_datetime(df.issue_time,utc=True).astype('int64'),ref['test'][0]))
                # v0.3 wrote float32 with shorter decimal formatting; compare the stored numeric precision.
                ck(f'{name}/{seed}/historical_truth_float32',np.array_equal(df[[f'y_{h}m' for h in H]].to_numpy(np.float32),ref['test'][1].astype(np.float32)))
    m=pd.DataFrame(allrows)
    stored=pd.read_csv(evidence/'audit/metrics_by_run.csv')
    keys=['run','family','seed','split','horizon_min']
    joined=stored.merge(m,on=keys,suffixes=('_stored','_new'),validate='one_to_one')
    ck('metric_table_rows',len(joined)==len(stored)==144)
    for key in ['rmse','mae','bias','pinball','picp80','mpiw80']:
        mask=joined[key+'_stored'].notna()
        near('metric_table/'+key,joined.loc[mask,key+'_new'],joined.loc[mask,key+'_stored'])
    pd.DataFrame(checks).to_csv(out/'integrity_checks.csv',index=False)
    pd.DataFrame(scalars).to_csv(out/'numerical_checks.csv',index=False)
    m.to_csv(out/'recomputed_metrics.csv',index=False)
    pd.DataFrame(calrows).to_csv(out/'calibration_by_seed.csv',index=False)
    pd.DataFrame(decompositions).to_csv(out/'corrections_by_seed.csv',index=False)
    candidates.to_csv(out/'validation_candidates_recomputed.csv',index=False)
    metric_checks=[x for x in scalars if x['check'].split('/')[-1] in ['rmse','mae','bias','pinball','picp80','mpiw80'] and '/metric_table/' not in x['check'] and not x['check'].startswith('metric_table')]
    report={'status':'passed','source_archive_scope':'v06 exports; no binary checkpoints included',
            'fits':18,'evaluations':12,'prediction_csvs':len(frames),'calibrated_interval_csvs':6,
            'checks_passed':len(checks),'primary_metric_scalars':sum(x['values'] for x in metric_checks),
            'primary_metric_max_difference':max(x['max_abs_difference'] for x in metric_checks),
            'all_numeric_values_checked_including_identities':sum(x['values'] for x in scalars),
            'all_numeric_max_difference':max(x['max_abs_difference'] for x in scalars),
            'selected_learning_rates':selection['choices'],
            'test_days_local_MST':len(np.unique(pd.to_datetime(ref['test'][0],utc=True).tz_convert('Etc/GMT+7').date)),
            'test_status':'retrospective; unadjusted descriptive comparisons only',
            'binary_checkpoint_reload_performed':False}
    (out/'audit_summary.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--code',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--old',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.evidence,a.code,a.out,a.old),indent=2))
