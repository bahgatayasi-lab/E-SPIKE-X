"""Standard and tabular external baselines on the locked v0.3 cohort.

Ridge/HGB hyperparameters are selected once per feature set using mean validation
RMSE across horizons. Calibration/test labels never enter fitting or selection.
Saved sklearn files are trusted local joblib artifacts; never load untrusted ones.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits
from train_revised import load_data
from validation_core import point_metrics,smart_persistence,persistence
from checkpoints import sha256_file

def export(root,name,data,pred,meta):
    rd=root/'runs'/name;rd.mkdir(parents=True,exist_ok=True)
    summary={'run':name,'mode':'external_tabular_baseline','feature_set':meta.get('feature_set'),'metrics':{},**meta}
    for split in ['validation','calibration','test']:
        ids=np.flatnonzero(data['split']==split);y=data['Y'][ids];p=pred[ids]
        m=point_metrics(y,p);summary['metrics'][split]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in m.items()}
        d=pd.DataFrame({'issue_time':pd.to_datetime(data['issue_ns'][ids],utc=True).astype(str),'split':split})
        for j,h in enumerate(data['horizons']):d[f'y_{h}m']=y[:,j];d[f'prediction_{h}m']=p[:,j]
        d.to_csv(rd/f'predictions_{split}.csv',index=False)
    (rd/'run_summary.json').write_text(json.dumps(summary,indent=2));return summary

def run(root,data_path):
    root=Path(root);data=load_data(data_path,'ghi_cloud');dh=sha256_file(data_path)
    j=data['feature_names'].index('x_ghi_0m');current=data['X'][:,j].astype(float)*1200.
    done=[];done.append(export(root,'persistence',data,persistence(current,4),{'dataset_id':dh,'no_training':True}))
    done.append(export(root,'smart_persistence_haurwitz',data,smart_persistence(current,data['clear_now'],data['clear_future']),
        {'dataset_id':dh,'no_training':True,'clear_sky_model':'USNO/NOAA timestamp geometry + Haurwitz','min_clear_ghi':20.,'clear_sky_index_upper_cap':None}))
    choices={'ridge':[{'alpha':v} for v in [.01,.1,1.,10.,100.]],'hist_gradient_boosting':[{'max_leaf_nodes':v} for v in [15,31]]}
    for feature in ['ghi','ghi_cloud']:
        d=load_data(data_path,feature);d['X']=d['X'].astype(np.float64);tr=d['split']=='train';va=d['split']=='validation'
        for family,grid in choices.items():
            name=f'{family}_{feature}';rd=root/'runs'/name;rd.mkdir(parents=True,exist_ok=True)
            scores=[];models=[];start=time.time()
            for cfg in grid:
                if family=='ridge':model=make_pipeline(StandardScaler(),Ridge(alpha=cfg['alpha']))
                else:model=MultiOutputRegressor(HistGradientBoostingRegressor(max_leaf_nodes=cfg['max_leaf_nodes'],learning_rate=.05,max_iter=200,l2_regularization=1.,min_samples_leaf=20,early_stopping=False,random_state=0),n_jobs=1)
                model.fit(d['X'][tr],d['Y'][tr]);v=model.predict(d['X'][va]);rmse=point_metrics(d['Y'][va],v)['rmse']
                scores.append({'candidate':cfg,'validation_rmse_by_horizon':rmse.tolist(),'mean_validation_rmse':float(rmse.mean())});models.append(model)
            best=int(np.argmin([s['mean_validation_rmse'] for s in scores]));model=models[best];pred=model.predict(d['X'])
            joblib.dump(model,rd/'fitted_model.joblib',compress=3)
            restored=joblib.load(rd/'fitted_model.joblib');probe=np.flatnonzero(va)[:32]
            delta=float(abs(restored.predict(d['X'][probe])-pred[probe]).max())
            if delta>1e-6:raise AssertionError('Serialized baseline failed reload')
            meta={'dataset_id':dh,'feature_set':feature,'selection':'mean RMSE across four horizons on validation only','candidates':scores,
                'selected_candidate':grid[best],'elapsed_seconds':time.time()-start,'reload_max_abs_diff':delta,
                'model_sha256':sha256_file(rd/'fitted_model.joblib'),'code_sha256':sha256_file(__file__)}
            if family=='hist_gradient_boosting':meta['fixed_parameters']={'learning_rate':.05,'max_iter':200,'l2_regularization':1.,'min_samples_leaf':20,'early_stopping':False,'random_state':0}
            done.append(export(root,name,d,pred,meta));print('COMPLETE',name,'choice',grid[best],flush=True)
    (root/'audit'/'baseline_campaign_summary.json').write_text(json.dumps(done,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--data');a=p.parse_args()
    with threadpool_limits(limits=1):run(Path(a.root),a.data or Path(a.root)/'data'/'tabular.npz')
if __name__=='__main__':main()
