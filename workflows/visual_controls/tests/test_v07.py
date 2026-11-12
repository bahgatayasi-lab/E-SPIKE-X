import copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import visual_controls as v
from checkpoints import atomic_save,make_payload,load_checked,fingerprint
from stage_data import FEATURES,load_common,fit_scalers,make_loader
from models import ForecastModel
from train_revised import seed_all
from audit_v06_exports import metrics
from paired_analysis import paired_ci

torch.set_num_threads(2)

@pytest.fixture
def data(tmp_path):
    rng=np.random.default_rng(727);n=16;nf=n+9
    t=pd.Timestamp('2025-08-01 14:00:00',tz='UTC').value+np.arange(nf,dtype=np.int64)*600_000_000_000
    windows=np.array([np.arange(i,i+10) for i in range(n)])
    a={'X':rng.uniform(.05,.8,(n,9)).astype('float32'),
       'Y':rng.uniform(100,500,(n,4)).astype('float32'),'R':rng.uniform(0,100,n).astype('float32'),
       'split':np.array(['train']*8+['validation']*4+['calibration']*2+['test']*2),
       'issue_ns':t[windows[:,-1]],'frame_ns':t,'window_indices':windows,
       'feature_names':np.array(FEATURES),'horizons':np.array(v.H),
       'frames_gray':rng.integers(0,256,(nf,64,64),dtype='uint8'),
       'frames_rgb':rng.integers(0,256,(nf,3,64,64),dtype='uint8')}
    p=tmp_path/'fixture.npz';np.savez_compressed(p,**a);return load_common(p,strict=False)

def config(information='retained'):
    c=copy.deepcopy(next(x['config'] for x in v.plan_controls()['runs'] if x['config']['visual_information']==information and x['config']['seed']==0))
    c.update(encoder='cnn',epochs=3,patience=10,batch_size=4)
    return c

def pretrained(data,path):
    sc=fit_scalers(data,'gate');seed_all(0)
    m=ForecastModel(9,mode='numeric',quantile=True,input_normalization='train_standard')
    m.num.net[0].mean.copy_(torch.tensor(sc['x_mean']));m.num.net[0].std.copy_(torch.tensor(sc['x_std']))
    opt=torch.optim.AdamW(m.parameters());sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    g=torch.Generator().manual_seed(0)
    c={'seed':0,'mode':'numeric','quantile':True,'feature_set':'ghi_cloud'}
    p=make_payload(m,opt,sch,g,epoch=1,best_epoch=1,best_val=1.,bad_epochs=0,config=c,dataset_id=data['_dataset_id'],scalers=sc,history=[])
    atomic_save(path,p);return path

def test_plan_is_six_validation_only():
    p=v.plan_controls();assert len(p['runs'])==6
    assert all(r['config']['validation_only'] and r['config']['gate_penalty']==0 for r in p['runs'])
    for seed in [0,1,2]:
        a,b=[x['config'] for x in p['runs'] if x['config']['seed']==seed]
        assert {k for k in a if a[k]!=b[k]}=={'visual_information','family'}

def test_parameterization_and_initial_state_are_equal():
    seed_all(0);a=v.build_control(config('retained'))
    seed_all(0);b=v.build_control(config('withheld'))
    assert v.trainer.state_digest(a.state_dict())==v.trainer.state_digest(b.state_dict())
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())

def test_withheld_predictions_invariant_to_images():
    m=v.build_control(config('withheld')).eval();x=torch.rand(2,9);r=torch.rand(2)
    with torch.no_grad():
        a=m(x,torch.rand(2,3,2,64,64),r)['prediction'];b=m(x,torch.zeros(2,3,2,64,64),r)['prediction']
    torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_frozen_reference_stays_eval_and_has_no_gradients():
    m=v.build_control(config());m.freeze_numeric();m.train()
    assert not m.num.training and all(not p.requires_grad for p in m.num.parameters())
    m(torch.rand(2,9),torch.rand(2,2,2,64,64),torch.rand(2))['prediction'].mean().backward()
    assert all(p.grad is None for p in m.num.parameters())

def test_rate_preserved_path_matches_original_when_donor_identical():
    m=v.build_control(config()).eval();x=torch.rand(2,9);r=torch.rand(2);im=torch.rand(2,3,2,64,64)
    sc={'r_mu':1.,'r_std':2.}
    a=v.controlled_forward(m,x,im,r,sc,'original')
    b=v.controlled_forward(m,x,im,r,sc,'permuted_window_keep_rate',im)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

def test_zero_rate_override_is_explicit():
    m=v.build_control(config()).eval();x=torch.rand(2,9);r=torch.rand(2);im=torch.zeros(2,3,2,64,64)
    sc={'r_mu':1.,'r_std':2.}
    a=v.controlled_forward(m,x,im,r,sc,'zero_visual')
    b=v.controlled_forward(m,x,im,r,sc,'zero_visual_keep_rate')
    torch.testing.assert_close(a['prediction'],b['prediction'],rtol=0,atol=0)

@pytest.mark.parametrize('condition',v.CONDITIONS)
def test_diagnostics_are_finite_sorted(condition):
    m=v.build_control(config()).eval();x=torch.rand(2,9);r=torch.rand(2);im=torch.rand(2,3,2,64,64)
    o=v.controlled_forward(m,x,im,r,{'r_mu':0.,'r_std':1.},condition,im.flip(0))
    assert torch.isfinite(o['prediction']).all() and torch.all(torch.diff(o['prediction'],dim=-1)>=0)

def test_no_nested_paths(tmp_path):
    with pytest.raises(ValueError):v.separate_paths(tmp_path/'v03',tmp_path/'v06',tmp_path)
    with pytest.raises(ValueError):v.separate_paths(tmp_path/'v03',tmp_path/'v06',tmp_path/'v06'/'new')
    v.separate_paths(tmp_path/'v03',tmp_path/'v06',tmp_path/'v07')

def test_scalers_ignore_heldout_targets(data):
    a=fit_scalers(data,'gate');b=copy.deepcopy(data);b['Y'][b['split']!='train']=-123456
    assert a==fit_scalers(b,'gate')

@pytest.mark.parametrize('information',['retained','withheld'])
def test_resume_and_checkpoint_reconstruction(data,tmp_path,monkeypatch,information):
    monkeypatch.setattr(v.trainer,'build',v.build_control)
    c=config(information);pre=pretrained(data,tmp_path/'pre.pt')
    full=tmp_path/'full';part=tmp_path/'part'
    v.trainer.train_one(data,full,c,'cpu',pre)
    first=v.trainer.train_one(data,part,c,'cpu',pre,stop_after=1)
    assert first['status']=='interrupted' and not (part/'fit_complete.json').exists()
    v.trainer.train_one(data,part,c,'cpu',pre)
    a=load_checked(full/'last.pt');b=load_checked(part/'last.pt')
    for k in a['model_state']:torch.testing.assert_close(a['model_state'][k],b['model_state'][k],rtol=0,atol=0)
    assert a['history']==b['history']
    assert not (part/'predictions_test.csv').exists() and not (part/'predictions_calibration.csv').exists()
    assert v.trainer.verify_completed(part,c,data['_dataset_id'])
    v.trainer.train_one(data,part,c,'cpu',pre)
    (part/'predictions_validation.csv').write_text('corrupt')
    with pytest.raises(ValueError):v.trainer.verify_completed(part,c,data['_dataset_id'])

def test_training_loader_never_receives_calibration_or_test(data,tmp_path,monkeypatch):
    monkeypatch.setattr(v.trainer,'build',v.build_control);original=v.trainer.make_loader;seen=[]
    def guarded(d,ids,*a,**kw):
        seen.extend(d['split'][ids].tolist());assert set(d['split'][ids])<={'train','validation'}
        return original(d,ids,*a,**kw)
    monkeypatch.setattr(v.trainer,'make_loader',guarded)
    c=config('withheld');c['epochs']=1
    v.trainer.train_one(data,tmp_path/'run',c,'cpu',pretrained(data,tmp_path/'pre.pt'))
    assert set(seen)=={'train','validation'}

def test_pair_starts_same_and_frozen_is_unchanged(data,tmp_path,monkeypatch):
    monkeypatch.setattr(v.trainer,'build',v.build_control);pre=pretrained(data,tmp_path/'pre.pt');states=[]
    for info in ['retained','withheld']:
        c=config(info);c['epochs']=1;dest=tmp_path/info
        v.trainer.train_one(data,dest,c,'cpu',pre);states.append(json.loads((dest/'initialization.json').read_text()))
    assert states[0]['model_sha256']==states[1]['model_sha256']
    assert states[0]['frozen_numeric_sha256']==states[1]['frozen_numeric_sha256']

def test_primary_metric_formulas():
    y=np.zeros((4,4));p=np.ones((4,4))*2
    m=metrics(y,p,False);np.testing.assert_array_equal(m['rmse'],[2]*4);np.testing.assert_array_equal(m['mae'],[2]*4)
    q=np.broadcast_to(np.array([-1.,0.,1.]),(4,4,3));m=metrics(y,q,True)
    np.testing.assert_array_equal(m['picp80'],[1]*4);np.testing.assert_array_equal(m['mpiw80'],[2]*4)

def test_bootstrap_exact_identity_and_constant_difference():
    times=pd.date_range('2026-04-01',periods=20,freq='12h',tz='UTC');truth=np.zeros((20,4))
    a=np.ones((3,20,4))*3;b=np.ones((3,20,4))
    rows=paired_ci(a,b,truth,times,B=100)
    for r in rows:assert r['difference']==2 and r['ci95_low']==2 and r['ci95_high']==2
    for r in paired_ci(a,a,truth,times,B=100):assert r['difference']==0 and r['ci95_low']==0 and r['ci95_high']==0

@pytest.mark.skipif(importlib.util.find_spec('snntorch') is None,reason='snntorch absent locally; required Colab preflight')
def test_snn_control_forward_backward():
    c=config('withheld');c['encoder']='snn';m=v.build_control(c);m.freeze_numeric();m.train()
    o=m(torch.rand(2,9),torch.rand(2,2,2,64,64),torch.rand(2))['prediction'];o.square().mean().backward()
    assert torch.isfinite(o).all() and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
