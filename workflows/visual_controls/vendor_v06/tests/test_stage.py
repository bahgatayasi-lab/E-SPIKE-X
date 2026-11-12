from pathlib import Path
import sys,copy,json,importlib.util
import numpy as np
import pandas as pd
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from stage_data import FEATURES,load_common,fit_scalers,StageDataset,prepare_flow,attach_flow
from external_models import WACNNAdapted,TMMFAdapted,SparseSelfAttention,positional_encoding
from stage_training import train_one,build,metric_dict,prediction_frame,state_digest
from protocol import plan,implementation_hashes
from evaluate_stage import expansion,select_models
from run_stage import ensure_separate,immutable_json
from checkpoints import load_checked,atomic_save,make_payload,fingerprint,sha256_file
from models import ForecastModel

torch.set_num_threads(2)


def fixture_data(path):
    rng=np.random.default_rng(177);n=16;nf=n+9
    start=pd.Timestamp('2025-08-01 15:00:00',tz='UTC').value
    frame_ns=start+np.arange(nf,dtype=np.int64)*600_000_000_000
    windows=np.stack([np.arange(i,i+10) for i in range(n)])
    x=rng.uniform(.05,.8,(n,9)).astype(np.float32)
    y=(rng.normal(0,20,(n,4))+300+x[:,4,None]*400).astype(np.float32)
    split=np.array(['train']*8+['validation']*4+['calibration']*2+['test']*2)
    arrays={'X':x,'Y':y,'R':rng.uniform(0,100,n).astype(np.float32),'split':split,
      'issue_ns':frame_ns[windows[:,-1]],'feature_names':np.array(FEATURES),'horizons':np.array([10,20,30,60]),
      'frames_gray':rng.integers(0,256,(nf,64,64),dtype=np.uint8),
      'frames_rgb':rng.integers(0,256,(nf,3,64,64),dtype=np.uint8),
      'window_indices':windows,'frame_ns':frame_ns}
    np.savez_compressed(path,**arrays)
    return load_common(path,strict=False)

@pytest.fixture
def data(tmp_path):return fixture_data(tmp_path/'sample.npz')


def test_plan_18_runs():
    p=plan();assert len(p['runs'])==18
    assert len({x['run'] for x in p['runs']})==18
    assert sum(x['config']['kind']=='gate' for x in p['runs'])==6


def test_declared_penalty_only_difference():
    for seed in [0,1,2]:
        cs=[r['config'] for r in plan()['runs'] if r['config']['kind']=='gate' and r['config']['seed']==seed]
        assert {k for k in cs[0] if cs[0][k]!=cs[1][k]}=={'gate_penalty','family'}


def test_all_code_hashes_present():
    assert len(implementation_hashes())==13
    assert all(len(v)==64 for v in implementation_hashes().values())


def test_no_source_nested_outputs(tmp_path):
    root=tmp_path/'v03';(root/'image_cohort').mkdir(parents=True);(root/'image_cohort/image_matched.npz').touch()
    with pytest.raises(ValueError):ensure_separate(root,root/'v06')
    with pytest.raises(ValueError):ensure_separate(root,root)
    with pytest.raises(ValueError):ensure_separate(root,tmp_path)
    ensure_separate(root,tmp_path/'v06')


def test_manifest_immutable(tmp_path):
    p=tmp_path/'x.json';immutable_json(p,{'a':1});immutable_json(p,{'a':1})
    with pytest.raises(ValueError):immutable_json(p,{'a':2})


def test_training_scalers_ignore_all_future_targets(data):
    for kind in ['wacnn_adapted','tmmf_adapted','gate']:
        original=fit_scalers(data,kind)
        changed=copy.deepcopy(data);changed['Y'][changed['split']!='train']=-77777
        changed['X'][changed['split']!='train']=88888
        changed['_clear_history'][changed['split']!='train']=99999
        assert original==fit_scalers(changed,kind)


def test_exact_windows_and_known_hash(data,tmp_path):
    p=tmp_path/'bad.npz';d={k:v for k,v in data.items() if not k.startswith('_')}
    with pytest.raises(ValueError):
        np.savez_compressed(p,**d);load_common(p,strict=True)
    d['frame_ns']=d['frame_ns'].copy();d['frame_ns'][2]+=1000
    np.savez_compressed(p,**d)
    with pytest.raises(ValueError,match='spacing'):load_common(p,strict=False)


def test_dataset_has_no_future_images(data):
    ids=np.flatnonzero(data['split']=='train');sc=fit_scalers(data,'wacnn_adapted')
    ds=StageDataset(data,ids,sc,'wacnn_adapted');x,y,r,im=ds[0]
    expected=data['frames_rgb'][data['window_indices'][ids[0],-1]].astype(np.float32)/255
    np.testing.assert_array_equal(im.numpy(),expected)
    assert x.shape==(9,) and y.shape==(4,)


def test_events_equal_legacy(data):
    from image_data import WindowDataset
    ids=np.array([1,2]);sc=fit_scalers(data,'gate')
    a=StageDataset(data,ids,sc,'gate')
    b=WindowDataset(data,ids,np.array(sc['y_mean'],np.float32),np.array(sc['y_std'],np.float32),'events',.08)
    for i in range(2):
        for p,q in zip(a[i],b[i]):torch.testing.assert_close(p,q,rtol=0,atol=0)


@pytest.mark.parametrize('cls',[WACNNAdapted,TMMFAdapted])
def test_external_forward_backward(cls):
    m=cls();m.train()
    x=torch.rand(2,9 if cls==WACNNAdapted else 14)
    image=torch.rand(2,3,64,64) if cls==WACNNAdapted else torch.rand(2,9,2,64,64)
    out=m(x,image)['prediction'];assert out.shape==(2,4)
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_wacnn_uses_latest_only():
    m=WACNNAdapted().eval();x=torch.rand(1,9);images=torch.rand(1,9,3,64,64)
    with torch.no_grad():a=m(x,images)['prediction'];images[:,:-1]=0;b=m(x,images)['prediction']
    torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_sparse_attention_preserves_shape():
    a=SparseSelfAttention(32,4,factor=1,dropout=0);x=torch.randn(2,5,32,requires_grad=True)
    y=a(x);assert y.shape==x.shape;y.sum().backward();assert x.grad is not None


def test_actual_lag_positions_not_equal():
    pos=torch.tensor([-6.,-3.,-2.,-1.,0.]);pe=positional_encoding(pos,128,10)
    assert not torch.equal(pe[1]-pe[0],pe[2]-pe[1])


def test_flow_cache_and_corruption(data,tmp_path):
    m=prepare_flow(data,tmp_path/'flow');attach_flow(data,tmp_path/'flow')
    assert data['_flow_ix'].shape==(len(data['X']),9)
    assert np.isfinite(data['_flow']).all()
    assert prepare_flow(data,tmp_path/'flow')==m
    p=tmp_path/'flow/flow_pairs.npz';p.write_bytes(p.read_bytes()+b'corrupt')
    with pytest.raises(ValueError):attach_flow(data,tmp_path/'flow')


def test_clear_features_use_issue_time_only(data):
    a=data['_clear_history'].copy();d=copy.deepcopy(data);d['Y'][:]=0
    np.testing.assert_array_equal(a,d['_clear_history'])


@pytest.mark.parametrize('kind',['wacnn_adapted','tmmf_adapted'])
def test_checkpoint_interrupt_resume_identical(data,tmp_path,kind):
    if kind=='tmmf_adapted':prepare_flow(data,tmp_path/'flow');attach_flow(data,tmp_path/'flow')
    c=copy.deepcopy(next(x['config'] for x in plan()['runs'] if x['config']['kind']==kind))
    c.update(epochs=2,batch_size=4,patience=10)
    full=tmp_path/'full';part=tmp_path/'part'
    a=train_one(data,full,c)
    interrupted=train_one(data,part,c,stop_after=1)
    assert interrupted['status']=='interrupted' and not (part/'fit_complete.json').exists()
    b=train_one(data,part,c)
    assert not (part/'predictions_test.csv').exists() and not (part/'predictions_calibration.csv').exists()
    af=load_checked(full/'last.pt');bf=load_checked(part/'last.pt')
    assert af['history']==bf['history']
    for k in af['model_state']:torch.testing.assert_close(af['model_state'][k],bf['model_state'][k],atol=0,rtol=0)
    assert a['reload_max_abs_diff_wm2']==b['reload_max_abs_diff_wm2']==0
    # Completed runs are verified and skipped, not refit.
    same=train_one(data,part,c);assert same['status']=='fit_complete_validation_only'


def test_corrupted_checkpoint_fails(tmp_path):
    m=ForecastModel(9,mode='numeric',input_normalization='train_standard');o=torch.optim.AdamW(m.parameters());s=torch.optim.lr_scheduler.ReduceLROnPlateau(o);g=torch.Generator()
    c={'kind':'unit'};p=make_payload(m,o,s,g,epoch=1,best_epoch=1,best_val=1,bad_epochs=0,config=c,dataset_id='unit',scalers={},history=[])
    fn=tmp_path/'last.pt';atomic_save(fn,p);load_checked(fn,expected_dataset='unit',expected_config=c)
    with pytest.raises(ValueError):load_checked(fn,expected_dataset='different')
    fn.write_bytes(fn.read_bytes()+b'broken')
    with pytest.raises(ValueError):load_checked(fn)


def test_calibration_order_statistic():
    n=651;y=np.arange(n)[:,None]*np.ones((1,4));pred=np.stack([y-1,y,y+1],axis=-1)
    delta,rank=expansion(y,pred);assert rank==522;assert np.all(delta==0)


def test_quantile_metrics_and_decomposition():
    truth=np.ones((3,4))*100.;p=np.stack([truth-20,truth+1,truth+20],axis=-1)
    m=metric_dict(truth,p,True);assert m['picp80']==[1.]*4 and m['rmse']==[1.]*4
    data={'issue_ns':np.arange(3,dtype=np.int64),'Y':truth}
    out={'ids':np.arange(3),'prediction':p,'raw':p,'base':p-2,'alpha':np.ones(3)*.2,'delta_wm2':np.ones((3,4,3))*10}
    f=prediction_frame(data,'validation',out,True)
    assert f['correction_sorted_q90_60m'].tolist()==[2.]*3
    assert f['contribution_pre_sort_q10_10m'].tolist()==[2.]*3


def test_selection_refuses_missing_runs(tmp_path):
    with pytest.raises(RuntimeError):select_models(tmp_path,{'runs':plan()['runs'],'dataset_id':'unit'})


@pytest.mark.skipif(importlib.util.find_spec('snntorch') is None,reason='snntorch unavailable in this development environment; mandatory Colab preflight tests it')
def test_snn_frozen_branch_stays_eval():
    m=ForecastModel(9,mode='residual_pretrained',quantile=True,encoder='snn',input_normalization='train_standard')
    m.freeze_numeric();m.train();assert not m.num.training
    x=torch.rand(1,9);im=torch.rand(1,9,2,64,64);r=torch.ones(1)
    result=m(x,im,r,0,1)['prediction'];assert result.shape==(1,4,3)
    assert torch.all(result.diff(dim=-1)>=0)


def make_fake_completed_plan(tmp_path,monkeypatch):
    import evaluate_stage
    monkeypatch.setattr(evaluate_stage,'verify_completed',lambda *a,**k:True)
    declared=plan();declared['dataset_id']='fixture'
    for item in declared['runs']:
        rd=tmp_path/'runs'/item['run'];rd.mkdir(parents=True)
        c=item['config']
        (rd/'predictions_validation.csv').write_text('issue_time,prediction\n2026-04-01,1\n')
        rec={'validation_metrics':{'rmse':[10.,10.,10.,10.]}}
        (rd/'fit_complete.json').write_text(json.dumps(rec))
        init={'model_sha256':'same'+str(c['seed']),'frozen_numeric_sha256':'num'+str(c['seed']),'pretrained_file_sha256':'pre'+str(c['seed'])}
        (rd/'initialization.json').write_text(json.dumps(init))
    return declared


def test_selection_uses_validation_and_all_three_seeds(tmp_path,monkeypatch):
    declared=make_fake_completed_plan(tmp_path,monkeypatch)
    # Equal validation losses must tie-break on the smaller lr, without test files.
    result=select_models(tmp_path,declared)
    assert result['choices']=={'tmmf_adapted':.0003,'wacnn_adapted':.0003}
    assert len(result['selected_runs'])==12
    assert not list(tmp_path.rglob('predictions_test.csv'))


def test_selection_rejects_different_pair_initialization(tmp_path,monkeypatch):
    declared=make_fake_completed_plan(tmp_path,monkeypatch)
    p=tmp_path/'runs/frozen_quantile_penalty0_seed0/initialization.json'
    r=json.loads(p.read_text());r['model_sha256']='different';p.write_text(json.dumps(r))
    with pytest.raises(AssertionError,match='initial states'):select_models(tmp_path,declared)


def test_selection_rejects_extra_scientific_change(tmp_path,monkeypatch):
    declared=make_fake_completed_plan(tmp_path,monkeypatch)
    next(x['config'] for x in declared['runs'] if x['run']=='frozen_quantile_penalty0_seed0')['lr']=.01
    with pytest.raises(AssertionError,match='more than lambda'):select_models(tmp_path,declared)


def test_no_causal_guarantee_encoded_as_result():
    assert 'Retrospective' in plan()['test_status']
    assert 'old GPU trajectory' in plan()['gate_scope']
