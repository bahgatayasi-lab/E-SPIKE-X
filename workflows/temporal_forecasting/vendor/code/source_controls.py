"""Read-only full-quantile decomposition of existing controls on validation only."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from checkpoints import load_checked,sha256_file
from train_revised import build_model
from stage_training import predict,prediction_frame,state_digest,runtime_identity,metric_dict
from stage_data import json_save,LEGACY

FAMILIES=['image_residual_pretrained_snn_events_ghi_cloud_point',
          'image_residual_gated_snn_events_ghi_cloud_quantile',
          'image_residual_pretrained_snn_events_ghi_cloud_quantile']


def verify_frozen_sources(source,data):
    """Ensure the same-seed numeric checkpoint is actually the frozen reference."""
    records=[]
    for seed in [0,1,2]:
        numeric=source/'runs'/f'image_numeric_snn_events_ghi_cloud_quantile_seed{seed}'/'best.pt'
        residual=source/'runs'/f'image_residual_pretrained_snn_events_ghi_cloud_quantile_seed{seed}'/'best.pt'
        n=load_checked(numeric,expected_dataset=data['_dataset_id'])
        r=load_checked(residual,expected_dataset=data['_dataset_id'])
        for name,expected in r['scientific_config']['implementation_hashes'].items():
            if sha256_file(LEGACY/name)!=expected:raise ValueError('Source implementation mismatch: '+name)
        ns={k:v for k,v in n['model_state'].items() if k.startswith('num.')}
        rs={k:v for k,v in r['model_state'].items() if k.startswith('num.')}
        if ns.keys()!=rs.keys() or any(not torch.equal(ns[k],rs[k]) for k in ns):
            raise ValueError('Frozen numerical reference differs from same-seed numerical checkpoint')
        records.append({'seed':seed,'numeric_checkpoint_sha256':sha256_file(numeric),
                        'historical_frozen_checkpoint_sha256':sha256_file(residual),
                        'numeric_tensor_state_sha256':state_digest(ns),'identical_frozen_reference':True})
    return records


def run_controls(source,out,data,device):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for family in FAMILIES:
        for seed in [0,1,2]:
            run=f'{family}_seed{seed}';rd=source/'runs'/run;dest=out/run;dest.mkdir(exist_ok=True)
            conf=json.loads((rd/'config.json').read_text())['scientific_config']
            ck=load_checked(rd/'best.pt',expected_dataset=data['_dataset_id'],expected_config=conf)
            for name,digest in conf['implementation_hashes'].items():
                if sha256_file(LEGACY/name)!=digest:raise ValueError('Source implementation mismatch')
            model=build_model(conf,9).to(device)
            if conf['mode']=='residual_pretrained':model.freeze_numeric()
            model.load_state_dict(ck['model_state']);model.eval()
            shim={'kind':'gate','quantile':conf['quantile'],'batch_size':conf['batch_size']}
            output=predict(model,data,'validation',ck['scalers'],shim,device,True)
            frame=prediction_frame(data,'validation',output,conf['quantile'])
            old=pd.read_csv(rd/'predictions_validation.csv')
            if not np.array_equal(pd.to_datetime(old.issue_time,utc=True).astype('int64'),pd.to_datetime(frame.issue_time,utc=True).astype('int64')):
                raise ValueError('Source validation time mismatch')
            columns=[f'prediction_{h}m' for h in [10,20,30,60]]
            if conf['quantile']:columns += [f'q{q}_{h}m' for h in [10,20,30,60] for q in [10,50,90]]
            diff=float(abs(old[columns].to_numpy()-frame[columns].to_numpy()).max())
            if diff>.001:raise ValueError(f'Source validation reproduction failed: {run}, max={diff}')
            frame.to_csv(dest/'validation_decomposition.csv',index=False)
            record={'run':run,'split':'validation','n':len(frame),'checkpoint_sha256':sha256_file(rd/'best.pt'),
                    'dataset_id':data['_dataset_id'],'replication_max_difference_wm2':diff,
                    'mean_alpha':float(output['alpha'].mean()),'fraction_alpha_lt_1e4':float((output['alpha']<1e-4).mean()),
                    'metrics':metric_dict(data['Y'][output['ids']].astype(float),output['prediction'],conf['quantile'])}
            records.append(record);json_save(dest/'completed.json',record)
            print('SOURCE CONTROL VERIFIED',run,flush=True)
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
    json_save(out/'source_controls_summary.json',{'controls':records,'environment':runtime_identity(),
        'note':'No training or test-set evaluation. Raw quantile residual indices may change order after sorting.'})
    return records
