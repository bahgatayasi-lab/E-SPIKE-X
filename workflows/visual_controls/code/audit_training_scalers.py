"""Verify training-fitted statistics and every v0.6 exported target against the immutable NPZ."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
EXPECTED='27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581'
H=[10,20,30,60]
def run(data_path,evidence,out):
    data_path,evidence,out=map(Path,[data_path,evidence,out]);out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(data_path.read_bytes()).hexdigest()
    if digest!=EXPECTED:raise ValueError('Unexpected dataset')
    with np.load(data_path,allow_pickle=False) as z:d={k:z[k] for k in ['X','Y','R','split','issue_ns']}
    mask=d['split']=='train';x,y,r=d['X'][mask],d['Y'][mask],d['R'][mask]
    stats={'x_mean':x.mean(0),'x_std':np.maximum(x.std(0),1e-6),'y_mean':y.mean(0),'y_std':np.maximum(y.std(0),1e-6),
           'r_mu':r.mean(),'r_std':max(r.std(),1e-6)}
    rows=[];targets=[]
    for path in sorted((evidence/'runs').glob('*/config.json')):
        c=json.loads(path.read_text())
        for key,value in stats.items():
            err=float(np.max(abs(value-np.asarray(c['scalers'][key]))))
            if err>1e-6:raise ValueError(f'{path.parent.name}: {key} differs')
            rows.append({'run':path.parent.name,'statistic':key,'max_abs_difference':err})
        for p in path.parent.glob('predictions_*.csv'):
            split=p.stem.removeprefix('predictions_');ids=np.flatnonzero(d['split']==split)
            f=pd.read_csv(p)
            if not np.array_equal(pd.to_datetime(f.issue_time,utc=True).astype('int64'),d['issue_ns'][ids]):
                raise ValueError('Export timestamp/cohort mismatch: '+str(p))
            err=float(np.max(abs(f[[f'y_{h}m' for h in H]].to_numpy(float)-d['Y'][ids].astype(float))))
            if err>1e-8:raise ValueError('Export target differs: '+str(p))
            targets.append({'run':path.parent.name,'split':split,'n':len(ids),'max_abs_target_difference':err})
    pd.DataFrame(rows).to_csv(out/'training_scaler_checks.csv',index=False)
    pd.DataFrame(targets).to_csv(out/'targets_vs_dataset.csv',index=False)
    result={'dataset_id':digest,'statistics_checked':len(rows),'prediction_target_files':len(targets),
            'max_target_difference':max(x['max_abs_target_difference'] for x in targets),'status':'passed'}
    (out/'training_data_verification.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--evidence',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(run(a.data,a.evidence,a.out),indent=2))
