import sys,json,csv,zipfile,io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import *
from prepare_confirmation import read_source,inventory,tabular,TRAILING,GHI,archive_cache
from report_confirmation import scores,boot_difference
from frozen_inference import EvaluationInputs,code_compatibility
from validation_core import causal_asof,smart_persistence

def write_csv(path,header,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)

def test_panel_fixed():
    p=panel();assert len(p)==48;assert len({x['family'] for x in p})==16;assert len({x['run'] for x in p})==48
    assert all(sorted(x['seed'] for x in p if x['family']==f)==[0,1,2] for f in set(x['family'] for x in p))
def test_scientific_no_fit():
    p=scientific_plan();assert not p['training'];assert not p['new_month_calibration'];assert len(p['primary_rmse_contrasts'])==4

def test_immutable(tmp_path):
    p=tmp_path/'a.json';immutable(p,{'a':1});immutable(p,{'a':1})
    with pytest.raises(ValueError):immutable(p,{'a':2})
def test_npz_checksum(tmp_path):
    p=tmp_path/'x.npz';atomic_npz(p,x=np.arange(3));assert np.array_equal(load_npz(p)['x'],np.arange(3))
    p.write_bytes(p.read_bytes()+b'bad')
    with pytest.raises(ValueError):load_npz(p)
def test_path_guard(tmp_path):
    project=tmp_path/'p';source=project/'data/confirmation_2026';source.mkdir(parents=True)
    with pytest.raises(ValueError):paths(project,source,source/'bad')
    assert paths(project,source,project/'revisions/v11')[2].name=='v11'
def test_lock(tmp_path):
    with lock(tmp_path):
        with pytest.raises(RuntimeError):
            with lock(tmp_path):pass
    assert not (tmp_path/'RUNNING.lock').exists()

def test_inventory_requires_both_months(tmp_path):
    files,missing=inventory(tmp_path);assert len(missing)==65;assert not files

def test_known_unused_suffix(tmp_path):
    old=read_json(ROOT/'docs/ghi_legacy_header.json');row=['0']*len(old)
    for k,v in {'Year':'2026','DOY':'152','MST':'600',GHI:'120'}.items():row[old.index(k)]=v
    p=tmp_path/'GHI-06-2026.csv';write_csv(p,old+TRAILING,[row])
    d,a,removed,invalid=read_source(p,'ghi','2026-06');assert d.ghi.iloc[0]==120;assert a['accepted_missing_unused_suffix_rows']==1

def test_no_arbitrary_truncation(tmp_path):
    header=['Year','DOY','MST',GHI];p=tmp_path/'GHI-06-2026.csv';write_csv(p,header,[[2026,152,600]])
    with pytest.raises(ValueError):read_source(p,'ghi','2026-06')

def test_duplicate_required_header(tmp_path):
    p=tmp_path/'a.csv';write_csv(p,['Year','DOY','MST',GHI,GHI],[[2026,152,600,1,1]])
    with pytest.raises(ValueError):read_source(p,'ghi','2026-06')

def test_valid_duplicate_resolution(tmp_path):
    p=tmp_path/'a.csv';write_csv(p,['Year','DOY','MST',GHI],[[2026,152,600,120],[2026,152,600,-99999]])
    d,a,r,b=read_source(p,'ghi','2026-06');assert len(d)==1;assert d.ghi.iloc[0]==120;assert len(r)==1

def test_conflicting_duplicates_stop(tmp_path):
    p=tmp_path/'a.csv';write_csv(p,['Year','DOY','MST',GHI],[[2026,152,600,120],[2026,152,600,121]])
    with pytest.raises(ValueError):read_source(p,'ghi','2026-06')

def test_filename_month_not_trusted(tmp_path):
    p=tmp_path/'a.csv';write_csv(p,['Year','DOY','MST',GHI],[[2026,182,600,120]])
    with pytest.raises(ValueError):read_source(p,'ghi','2026-06')

def test_cloud_invalid_no_imputation(tmp_path):
    from audit_and_prepare import CLOUD_MAP
    p=tmp_path/'a.csv';write_csv(p,['Year','DOY','MST']+list(CLOUD_MAP),[[2026,152,600,10,20,5,15],[2026,152,610,101,20,5,15]])
    d,a,_,_=read_source(p,'cloud','2026-06');assert a['invalid_records']==1;assert d.iloc[1]['BRBG_cloud']!=d.iloc[1]['BRBG_cloud']

def test_backward_only():
    obs=pd.DataFrame({'observed_at':pd.to_datetime(['2026-06-01T12:00Z','2026-06-01T12:10Z']),'ghi':[100,999]})
    a=causal_asof(pd.to_datetime(['2026-06-01T12:09Z']),obs,['ghi'],max_age='10min');assert a.ghi.iloc[0]==100

def test_month_target_boundary():
    times=pd.date_range('2026-06-30 11:00',periods=900,freq='min',tz=TZ).tz_convert('UTC')
    ghi=pd.DataFrame({'observed_at':times,'ghi':np.full(len(times),500.)})
    issues=pd.to_datetime(['2026-06-30 22:50:00-07:00','2026-06-30 23:10:00-07:00'],utc=True)
    clouds=pd.DataFrame({'observed_at':issues,**{c:[20.,20.] for c in FEATURES[:4]}})
    m=tabular(ghi,clouds,'2026-06');assert not bool(m.eligible.iloc[-1]);assert m.actual_target_time_60m.iloc[-1]>pd.Timestamp('2026-07-01',tz=TZ)

def test_exact_windows():
    from prepare_images import window_index
    t=pd.date_range('2026-06-01T12:00Z',periods=11,freq='10min');ids,w=window_index(t,t[-2:]);assert len(ids)==2;assert w.shape==(2,10)
    ids,w=window_index(t.delete(5),t[-2:]);assert len(ids)==0

def test_metrics_manual():
    y=np.zeros((4,4));p=np.ones((4,4))*2;s=scores(y,p);np.testing.assert_allclose(s['rmse'],2);np.testing.assert_allclose(s['bias'],2)
def test_quantile_coverage():
    y=np.zeros((4,4));p=y.copy();q=np.stack([y-1,y,y+1],axis=2);s=scores(y,p,q)
    np.testing.assert_allclose(s['raw_coverage80'],1);np.testing.assert_allclose(s['raw_width80'],2);np.testing.assert_allclose(s['raw_interval_score80'],2)
def test_smart_persistence_fallback():
    v=smart_persistence([10,20],[0,100],np.ones((2,4))*200);np.testing.assert_allclose(v[0],10);np.testing.assert_allclose(v[1],40)
def test_cluster_bootstrap_fixed_contrast():
    y=np.zeros((8,4));a=np.ones((3,8,4));b=np.ones((3,8,4))*2;dates=np.array(['a','a','b','b','c','c','d','d']);months=np.array(['j']*4+['k']*4)
    r=boot_difference(y,a,b,dates,months,repetitions=100)
    assert all(abs(x['rmse_difference']+1)<1e-12 and abs(x['ci95_low']+1)<1e-12 for x in r)
def test_input_dataset_no_target_return():
    d={'X':np.ones((1,9),np.float32),'R':np.array([0.]),'Y':np.full((1,4),np.nan)}
    c={'mode':'numeric','feature_set':'ghi'};x,r,img=EvaluationInputs(d,[0],c,'v03')[0];assert x.shape==(5,);assert img.numel()==0

def test_withheld_images_no_information():
    d={'X':np.ones((1,9),np.float32),'R':np.array([0.]),'window_indices':np.arange(10).reshape(1,10),'frames_gray':np.arange(10)[:,None,None]*np.ones((10,64,64),np.uint8)*30}
    c={'mode':'residual_pretrained','kind':'gate','visual_information':'withheld'}
    x,r,img=EvaluationInputs(d,[0],c,'v07')[0];assert img.shape==(9,2,64,64);assert img.sum()==0

def test_rgb_endpoint_history():
    d={'X':np.ones((1,9),np.float32),'R':np.array([0.]),'window_indices':np.arange(10).reshape(1,10),'frames_rgb':np.arange(10,dtype=np.uint8)[:,None,None,None]*np.ones((10,3,64,64),np.uint8)}
    c={'mode':'direct_fusion','representation':'rgb'};x,r,img=EvaluationInputs(d,[0],c,'v03')[0];assert img.shape==(9,3,64,64);assert np.isclose(float(img[0,0,0,0]),1/255.)

def test_numeric_forward_without_grad():
    import torch
    from train_revised import build_model
    c={'mode':'numeric','quantile':False,'encoder':'snn','input_normalization':'train_standard'};m=build_model(c,9);m.eval();m.requires_grad_(False)
    with torch.inference_mode():o=m(torch.zeros(2,9))
    assert o['prediction'].shape==(2,4);assert not o['prediction'].requires_grad

def test_snn_runtime_when_available():
    pytest.importorskip('snntorch')
    import torch
    from models import ForecastModel
    m=ForecastModel(9,mode='residual_pretrained',quantile=True,encoder='snn',img_size=64,input_normalization='train_standard');m.freeze_numeric();m.eval()
    with torch.inference_mode():o=m(torch.zeros(1,9),torch.zeros(1,9,2,64,64),torch.zeros(1))
    assert o['prediction'].shape==(1,4,3);assert torch.isfinite(o['prediction']).all()

def test_new_labels_do_not_affect_inference():
    import torch
    from train_revised import build_model
    from frozen_inference import predict
    c={'mode':'numeric','quantile':False,'encoder':'snn','input_normalization':'train_standard','feature_set':'ghi_cloud','batch_size':2}
    m=build_model(c,9);m.eval();sc={'y_mean':[0]*4,'y_std':[1]*4,'r_mu':0,'r_std':1}
    d={'X':np.ones((2,9),np.float32),'R':np.zeros(2),'Y':np.zeros((2,4))}
    a=predict(m,d,np.arange(2),c,sc,'v03','cpu')['prediction'];d['Y'][:]=1e8
    b=predict(m,d,np.arange(2),c,sc,'v03','cpu')['prediction'];np.testing.assert_array_equal(a,b)

def test_full_reporting_and_export_synthetic(tmp_path):
    from report_confirmation import report
    from run_confirmation import export
    marks={}
    for month in MONTHS:
        dates=pd.to_datetime([f'{month}-01T19:00Z',f'{month}-01T19:10Z',f'{month}-02T19:00Z',f'{month}-02T19:10Z'])
        truth=np.full((4,4),500.,np.float32);x=np.full((4,9),.4,np.float32)
        atomic_npz(tmp_path/f'data/common_{month}.npz',X=x,Y=truth,issue_ns=dates.as_unit('ns').asi8,clear_now=np.full(4,800.),clear_future=np.full((4,4),800.))
        pd.DataFrame({'issue_time':dates.astype(str),'x_ghi_0m':np.full(4,500.)}).to_csv(tmp_path/f'data/manifest_{month}.csv.gz',index=False)
        for idx,item in enumerate(panel()):
            dest=tmp_path/'predictions'/month/item['run'];dest.mkdir(parents=True)
            f=pd.DataFrame({'issue_time':dates.astype(str)})
            for h in H:
                f[f'y_{h}m']=500.;f[f'prediction_{h}m']=500.+idx/100.
                if 'quantile' in item['run'] or item['source']=='v07':
                    for q,off in [(10,-10),(50,0),(90,10)]:f[f'q{q}_{h}m']=500.+idx/100.+off
            f.to_csv(dest/'predictions.csv',index=False)
            atomic_json(dest/'complete.json',{'artifacts':{'predictions.csv':digest(dest/'predictions.csv')}})
            marks[str((dest/'complete.json').relative_to(tmp_path))]=digest(dest/'complete.json')
    atomic_json(tmp_path/'audit/inference_complete.json',{'artifacts':marks})
    result=report(tmp_path);assert result['new_month_model_evaluations']==96
    metrics=pd.read_csv(tmp_path/'reports/metrics_by_model_seed.csv');assert len(metrics)==600
    ci=pd.read_csv(tmp_path/'reports/predeclared_rmse_contrasts.csv');assert len(ci)==48
    export(tmp_path)
    with zipfile.ZipFile(tmp_path/'reports/E_SPIKE_X_v11_Temporal_Confirmation_Evidence.zip') as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('MANIFEST.json'))
        import hashlib
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
