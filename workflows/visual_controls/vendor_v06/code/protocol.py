"""Declared before this stage's full training. No test-driven search."""
from __future__ import annotations
import json
from pathlib import Path
import sys
LEGACY=Path(__file__).resolve().parents[1]/'legacy_v03'
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
from checkpoints import fingerprint,sha256_file

BASE={'batch_size':128,'weight_decay':.0001,'patience':10,'min_delta':.0001,
      'ramp_weighting':True,'ramp_k':1.5,'epochs':80,'quantile':False,
      'loss':'weighted_standardized_target_smooth_l1_beta1','scheduler':'ReduceLROnPlateau factor0.5 patience6',
      'input_normalization':'featurewise training-only standardization'}

def plan():
    out=[]
    for model in ['wacnn_adapted','tmmf_adapted']:
        for lr in [.001,.0003]:
            for seed in [0,1,2]:
                c={**BASE,'kind':model,'lr':lr,'seed':seed,'gate_penalty':0.,
                   'mode':model,'family':model,'source_doi':('10.1109/ICPSASIA61913.2024.10761166' if model=='wacnn_adapted' else '10.1016/j.apenergy.2023.121160')}
                c['architecture'] = ({'in_dim':9,'image_size':64} if model=='wacnn_adapted' else
                    {'in_dim':9,'width':128,'heads':8,'patch':8,'image_size':64,'dropout':.1})
                out.append({'run':f'{model}_lr{lr:g}_seed{seed}','config':c})
    for penalty in [.1,0.]:
        for seed in [0,1,2]:
            c={**BASE,'kind':'gate','lr':.001,'seed':seed,'gate_penalty':penalty,
               'quantile':True,'loss':'weighted_standardized_target_pinball_0.1_0.5_0.9',
               'mode':'residual_pretrained','family':f'frozen_quantile_penalty_{penalty:g}',
               'encoder':'snn','representation':'events','motion_aware':True,'t_steps':4,'theta':.08}
            out.append({'run':f'frozen_quantile_penalty{penalty:g}_seed{seed}','config':c})
    return {'version':'v0.6','runs':out,'training_runs':18,
            'external_trials':12,'paired_gate_runs':6,
            'selection':'Per external family select one learning rate by arithmetic mean of validation RMSE over four horizons and three seeds. Ties choose lower learning rate.',
            'test_status':'Retrospective development evaluation; dates already inspected. Test/calibration exports only after all planned fits and validation selection.',
            'gate_scope':'Paired penalty contrast; same new initializer and frozen same-seed numeric weights. No claim of reproducing the old GPU trajectory.'}

def implementation_hashes():
    root=Path(__file__).resolve().parent
    names=['external_models.py','stage_data.py','stage_training.py','protocol.py','run_stage.py','evaluate_stage.py','source_controls.py']
    result={name:sha256_file(root/name) for name in names}
    for name in ['checkpoints.py','models.py','image_data.py','train_revised.py','solar_reference.py','validation_core.py']:
        result['legacy_v03/'+name]=sha256_file(LEGACY/name)
    return result
