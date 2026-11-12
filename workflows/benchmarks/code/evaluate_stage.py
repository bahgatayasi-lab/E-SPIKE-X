"""Post-selection retrospective exports and calibration; never used in fitting."""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
from checkpoints import fingerprint,sha256_file,load_checked
from stage_data import json_save
from stage_training import build,predict,prediction_frame,metric_dict,verify_completed,state_digest


def select_models(out,declared):
    out=Path(out);rows=[]
    for item in declared['runs']:
        rd=out/'runs'/item['run'];c=item['config']
        if not verify_completed(rd,c,declared['dataset_id']):raise RuntimeError('Not all 18 fits are complete: '+rd.name)
        rec=json.loads((rd/'fit_complete.json').read_text())
        if c['kind']!='gate':
            score=float(np.mean(rec['validation_metrics']['rmse']))
            rows.append({'run':item['run'],'family':c['kind'],'lr':c['lr'],'seed':c['seed'],'score':score,
                         'validation_csv_sha256':sha256_file(rd/'predictions_validation.csv')})
    df=pd.DataFrame(rows);summary=df.groupby(['family','lr'],as_index=False).agg(score=('score','mean'),seeds=('seed','nunique'))
    if not (summary.seeds==3).all():raise ValueError('Need all three seeds for every candidate')
    selected=[];choices={}
    for family,group in summary.groupby('family'):
        winner=group.sort_values(['score','lr']).iloc[0];choices[family]=float(winner.lr)
        selected.extend(df.loc[(df.family==family)&(df.lr==winner.lr),'run'].tolist())
    selected.extend(x['run'] for x in declared['runs'] if x['config']['kind']=='gate')
    paired=[]
    for seed in [0,1,2]:
        r1=json.loads((out/'runs'/f'frozen_quantile_penalty0.1_seed{seed}'/'initialization.json').read_text())
        r0=json.loads((out/'runs'/f'frozen_quantile_penalty0_seed{seed}'/'initialization.json').read_text())
        for key in ['model_sha256','frozen_numeric_sha256','pretrained_file_sha256']:
            if r1[key]!=r0[key]:raise AssertionError('Paired initial states are not identical')
        c1=next(x['config'] for x in declared['runs'] if x['run']==f'frozen_quantile_penalty0.1_seed{seed}')
        c0=next(x['config'] for x in declared['runs'] if x['run']==f'frozen_quantile_penalty0_seed{seed}')
        differences={k for k in set(c1)|set(c0) if c1.get(k)!=c0.get(k)}
        if differences!={'family','gate_penalty'}:raise AssertionError('Penalty pair changes more than lambda: '+str(differences))
        paired.append({'seed':seed,'identical_initial_state':True,'identical_frozen_reference':True,'only_scientific_difference':'gate_penalty'})
    decision={'declaration_hash':fingerprint(declared),'selection_split':'validation','choices':choices,
              'selected_runs':selected,'candidates':rows,'paired_checks':paired,
              'selection_rule':'Mean validation RMSE over horizons and seeds; lower lr on an exact tie',
              'interpretation':'Retrospective; no independently unseen test claim'}
    path=out/'audit'/'selection.json'
    if path.exists() and json.loads(path.read_text())!=decision:raise ValueError('Existing selection differs; no silent reselection')
    json_save(path,decision);summary.to_csv(out/'audit'/'validation_candidates.csv',index=False)
    return decision


def expansion(cal_true,cal_pred,coverage=.8):
    score=np.maximum.reduce([cal_pred[:,:,0]-cal_true,cal_true-cal_pred[:,:,2],np.zeros_like(cal_true)])
    rank=math.ceil((len(score)+1)*coverage)
    if rank>len(score):raise ValueError('Too few calibration samples for finite interval')
    return np.partition(score,rank-1,axis=0)[rank-1],rank


def evaluate(out,data,declared,decision,device):
    out=Path(out)
    if decision['declaration_hash']!=fingerprint(declared):raise ValueError('Selection/declaration mismatch')
    if select_models(out,declared)!=decision:raise ValueError('Selection no longer matches verified validation records')
    records=[]
    for run in decision['selected_runs']:
        item=next(x for x in declared['runs'] if x['run']==run);c=item['config'];rd=out/'runs'/run
        if not verify_completed(rd,c,data['_dataset_id']):raise ValueError('Incomplete selected run')
        ck=load_checked(rd/'best.pt',expected_dataset=data['_dataset_id'],expected_config=c)
        model=build(c).to(device)
        if c['kind']=='gate':model.freeze_numeric()
        model.load_state_dict(ck['model_state']);model.eval()
        summary={'run':run,'family':c['family'],'seed':c['seed'],'quantile':c['quantile'],'dataset_id':data['_dataset_id'],
                 'selection_hash':fingerprint(decision),'best_checkpoint_sha256':sha256_file(rd/'best.pt'),
                 'test_status':'retrospective; not independent confirmation','metrics':{}}
        outputs={}
        for split in ['validation','calibration','test']:
            o=predict(model,data,split,ck['scalers'],c,device,True);outputs[split]=o
            frame=prediction_frame(data,split,o,c['quantile'])
            if split=='validation':
                prior=pd.read_csv(rd/'predictions_validation.csv')
                if prior.shape!=frame.shape or list(prior.columns)!=list(frame.columns):raise ValueError('Validation export schema changed')
                cols=[k for k in frame.columns if k not in ['issue_time','split']]
                if not np.allclose(prior[cols].to_numpy(float),frame[cols].to_numpy(float),rtol=1e-7,atol=.001):raise ValueError('Validation predictions changed after selection')
                # Keep the original immutable validation CSV and its recorded hash.
            else:
                frame.to_csv(rd/f'predictions_{split}.csv',index=False)
            metrics=metric_dict(data['Y'][o['ids']].astype(float),o['prediction'],c['quantile'])
            summary['metrics'][split]=metrics
            if 'alpha' in o:summary.setdefault('gate',{})[split]={'mean':float(o['alpha'].mean()),'fraction_lt_1e4':float((o['alpha']<1e-4).mean())}
            for j,h in enumerate([10,20,30,60]):
                rows={'run':run,'family':c['family'],'seed':c['seed'],'split':split,'horizon_min':h}
                rows.update({key:value[j] for key,value in metrics.items() if key!='n'});records.append(rows)
        if c['quantile']:
            ca=outputs['calibration'];te=outputs['test'];truth=data['Y'][ca['ids']].astype(float)
            q,rank=expansion(truth,ca['prediction']);lower=te['prediction'][:,:,0]-q;upper=te['prediction'][:,:,2]+q
            testtruth=data['Y'][te['ids']].astype(float)
            interval=(upper-lower)+10*(lower-testtruth)*(testtruth<lower)+10*(testtruth-upper)*(testtruth>upper)
            cal={'fit_split':'calibration','n':len(truth),'order_statistic_rank':rank,'expansion_wm2':q.tolist(),
                 'test_picp80':((testtruth>=lower)&(testtruth<=upper)).mean(0).tolist(),'test_width':(upper-lower).mean(0).tolist(),
                 'test_interval_score80':interval.mean(0).tolist(),'coverage_guarantee':'none claimed under temporal dependence/distribution shift'}
            summary['calibration']=cal
            frame=pd.DataFrame({'issue_time':pd.to_datetime(data['issue_ns'][te['ids']],utc=True).astype(str)})
            for j,h in enumerate([10,20,30,60]):frame[f'lower_{h}m']=lower[:,j];frame[f'upper_{h}m']=upper[:,j]
            frame.to_csv(rd/'test_calibrated_intervals.csv',index=False)
        json_save(rd/'evaluation.json',summary);print('EVALUATED',run,flush=True)
        del model
    frame=pd.DataFrame(records);frame.to_csv(out/'audit'/'metrics_by_run.csv',index=False)
    numeric=[c for c in frame.columns if c not in ['run','family','seed','split','horizon_min']]
    frame.groupby(['family','split','horizon_min'])[numeric].agg(['mean','std']).to_csv(out/'audit'/'metrics_summary.csv')
    json_save(out/'audit'/'evaluation_complete.json',{'selection_hash':fingerprint(decision),'evaluated_runs':len(decision['selected_runs']),
        'fits_completed':len(declared['runs']),'status':'complete','note':'All candidates retained; only validation-selected external settings evaluated on test. No automatic superiority claim.'})
