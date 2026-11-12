"""Regression tests for the exact historical target compatibility repair."""
import io,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from historical_identity import (validate_historical_targets,validate_historical_times,
                                 validate_historical_predictions,VERIFICATION_SCHEMA)
from repair_provenance import record_repair_provenance,IDENTITY_FIELDS
from common import atomic_json


def targets():
    return np.array([[177.395,170.12,69.9465,1024.1234],
                     [4.123456,337.627,0.,997.12345]],np.float32)


def csv_roundtrip(y):
    return pd.read_csv(io.StringIO(pd.DataFrame(y).to_csv(index=False)),
                       float_precision='round_trip').to_numpy(float)


def test_realistic_v03_short_strings_exact_at_float32():
    y=targets();a=csv_roundtrip(y)
    assert not np.array_equal(a,y.astype(float))
    r=validate_historical_targets(a,y,'v03')
    assert r['exact_source_precision_identity']
    assert r['policy']=='exact_float32_roundtrip_original_v03_export'
    assert not r['fixed_decimal_rounding_used']


def test_three_decimal_rounding_is_not_a_valid_general_repair():
    y=targets();a=csv_roundtrip(y)
    assert not np.array_equal(np.round(y.astype(float),3),a)
    validate_historical_targets(a,y,'v03')


@pytest.mark.parametrize('source',['v06','v07'])
def test_newer_sources_keep_exact_float64_check(source):
    y=targets();a=csv_roundtrip(y.astype(float))
    assert np.array_equal(a,y.astype(float))
    assert validate_historical_targets(a,y,source)['raw_float64_identical']


@pytest.mark.parametrize('source',['v06','v07'])
def test_shortened_targets_not_accepted_for_newer_writers(source):
    with pytest.raises(ValueError,match='Historical targets differ'):
        validate_historical_targets(csv_roundtrip(targets()),targets(),source)


@pytest.mark.parametrize('source',['v03','v06','v07'])
def test_real_target_edit_rejected(source):
    y=targets();a=csv_roundtrip(y if source=='v03' else y.astype(float));a[0,0]+=.01
    with pytest.raises(ValueError,match='Historical targets differ'):
        validate_historical_targets(a,y,source)


def test_one_float32_step_edit_is_rejected():
    y=targets();a=y.astype(float)
    a[0,0]=float(np.nextafter(y[0,0],np.float32(np.inf)))
    with pytest.raises(ValueError,match='Historical targets differ'):
        validate_historical_targets(a,y,'v03')


@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_nonfinite_target_rejected(value):
    y=targets();a=y.astype(float);a[0,0]=value
    with pytest.raises(ValueError,match='Nonfinite'):
        validate_historical_targets(a,y,'v03')


def test_dtype_is_not_guessed():
    y=targets().astype(float)
    with pytest.raises(ValueError,match='dtype changed'):
        validate_historical_targets(y,y,'v03')


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError,match='Unknown historical'):
        validate_historical_targets(targets(),targets(),'v99')


def test_target_shape_and_order_are_not_silently_repaired():
    y=targets()
    with pytest.raises(ValueError,match='shapes differ'):
        validate_historical_targets(y[:1],y,'v03')
    with pytest.raises(ValueError,match='Historical targets differ'):
        validate_historical_targets(y[::-1],y,'v03')


def test_time_identity_order_and_validity():
    t=np.array([100,200,300],dtype=np.int64)
    validate_historical_times(t,t)
    with pytest.raises(ValueError,match='times differ'):
        validate_historical_times(t[::-1],t)
    with pytest.raises(ValueError,match='Duplicate'):
        validate_historical_times(np.array([100,100,300]),t)
    with pytest.raises(ValueError,match='NaT'):
        validate_historical_times(np.array([np.iinfo(np.int64).min,200,300]),t)


def test_prediction_threshold_unchanged_and_no_nan_bypass():
    p=np.zeros((2,4))
    assert validate_historical_predictions(p+.001,p,'example')==.001
    with pytest.raises(ValueError,match='reproduction failed'):
        validate_historical_predictions(p+.00101,p,'example')
    q=p.copy();q[0,0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):
        validate_historical_predictions(q,p,'example')


def make_locks(tmp_path):
    old=tmp_path/'v11_temporal_confirmation';new=tmp_path/'v11_1_temporal_confirmation'
    base={k:{'frozen':True} for k in IDENTITY_FIELDS}
    base['scientific_plan']={'historical_validation_tolerance_wm2':.001}
    for d in [old,new]:atomic_json(d/'audit/source_lock.json',base)
    return old,new,base


def test_repair_link_does_not_modify_previous_lock(tmp_path):
    old,new,base=make_locks(tmp_path);before=(old/'audit/source_lock.json').read_bytes()
    a=record_repair_provenance(old,new)
    assert a['identical_fields']==list(IDENTITY_FIELDS)
    assert (old/'audit/source_lock.json').read_bytes()==before
    assert (new/'audit/repair_provenance.json').is_file()


def test_repair_link_rejects_changed_sources(tmp_path):
    old,new,base=make_locks(tmp_path);base['new_sources']={'changed':True}
    atomic_json(new/'audit/source_lock.json',base)
    with pytest.raises(ValueError,match='Sources or scientific plan changed'):
        record_repair_provenance(old,new)


def test_repair_link_does_not_reset_an_already_scored_campaign(tmp_path):
    old,new,_=make_locks(tmp_path)
    p=old/'predictions/2026-06/run/predictions.csv';p.parent.mkdir(parents=True);p.write_text('x\n1\n')
    with pytest.raises(RuntimeError,match='predictions exist'):
        record_repair_provenance(old,new)


def test_repair_link_rejects_active_writer(tmp_path):
    old,new,_=make_locks(tmp_path);(old/'RUNNING.lock').write_text('{}')
    with pytest.raises(RuntimeError,match='writer lock'):
        record_repair_provenance(old,new)


def test_repair_link_supports_no_prior_lock(tmp_path):
    old,new,_=make_locks(tmp_path);(old/'audit/source_lock.json').unlink()
    assert record_repair_provenance(old,new)['status'].startswith('no_prior_source_lock')


def test_historic_verify_integration_checks_all_targets_before_models(tmp_path,monkeypatch):
    import frozen_inference as fi
    # A synthetic 613-row historic-only cohort. No new-month files are created.
    count=613;y=np.tile(targets()[0],(count,1));times=np.arange(count,dtype=np.int64)*600_000_000_000+1800000000000000000
    items=[dict(run=f'fake_{src}',source=src,family='test',seed=0) for src in ('v03','v06','v07')]
    data={'Y':y,'issue_ns':times,'split':np.array(['validation']*count)}
    monkeypatch.setattr(fi,'panel',lambda:items)
    monkeypatch.setattr(fi,'load_common',lambda path:data)
    monkeypatch.setattr(fi,'attach_flow',lambda data,folder:None)
    calls=[]
    def load_model(project,item,device):
        calls.append(item['run']);return object(),{'quantile':False},{}
    monkeypatch.setattr(fi,'load_model',load_model)
    monkeypatch.setattr(fi,'predict',lambda *args:{'prediction':np.full((count,4),500.)})
    for item in items:
        rd=fi.run_dir(tmp_path,item);rd.mkdir(parents=True)
        (rd/'best.pt').write_bytes(b'synthetic-placeholder-not-a-checkpoint')
        f=pd.DataFrame({'issue_time':pd.to_datetime(times,utc=True).astype(str)})
        for j,h in enumerate(fi.H):
            f[f'y_{h}m']=y[:,j] if item['source']=='v03' else y[:,j].astype(float)
            f[f'prediction_{h}m']=500.
        f.to_csv(rd/'predictions_validation.csv',index=False)
    out=tmp_path/'new_output'
    rec=fi.historic_verify(tmp_path,out,'cpu')
    assert len(calls)==3 and rec['models']==3
    assert rec['verification_schema']==VERIFICATION_SCHEMA
    assert all(r['target_check']['exact_source_precision_identity'] for r in rec['records'])
    assert (out/'audit/historical_targets_verified.json').is_file()
    assert fi.historic_verify(tmp_path,out,'cpu')==rec  # Safe resume.
    assert len(calls)==3


def test_actual_target_mismatch_stops_before_predicting(tmp_path,monkeypatch):
    import frozen_inference as fi
    y=np.tile(targets()[0],(613,1));t=np.arange(613,dtype=np.int64)*600_000_000_000+1800000000000000000
    item=dict(run='bad_historical',source='v03',family='test',seed=0)
    monkeypatch.setattr(fi,'panel',lambda:[item])
    monkeypatch.setattr(fi,'load_common',lambda _:dict(Y=y,issue_ns=t,split=np.array(['validation']*613)))
    monkeypatch.setattr(fi,'attach_flow',lambda *_:pytest.fail('Flow should not load'))
    monkeypatch.setattr(fi,'load_model',lambda *_:pytest.fail('Model should not load'))
    rd=fi.run_dir(tmp_path,item);rd.mkdir(parents=True)
    f=pd.DataFrame({'issue_time':pd.to_datetime(t,utc=True).astype(str)})
    for j,h in enumerate(fi.H):f[f'y_{h}m']=y[:,j]
    f.loc[0,'y_10m']+=1.
    f.to_csv(rd/'predictions_validation.csv',index=False)
    with pytest.raises(ValueError,match='Historical targets differ'):
        fi.historic_verify(tmp_path,tmp_path/'output','cpu')
