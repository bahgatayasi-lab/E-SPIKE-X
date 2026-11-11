from __future__ import annotations
import csv, json, sys, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import temporal_operational as t
import numpy as np
import pandas as pd
from common import sha256, atomic_json, MINUTE_NS, TZ
from physics import Battery, BatteryState, pv_ac_kw
from replay import forecast_at, simulate_day, frame_from_trace, audit_trace


def mini_trace():
    b=Battery();state=BatteryState(b);rows=[];previous=0.
    for i in range(20):
        pv,target=(800.,400.) if i<10 else (0.,300.)
        r=state.step(pv,target);delta=r['grid_kw']-previous if i else 0.
        rows.append({'pv_kw':pv,'target_kw':target,**r,'previous_grid_kw':previous,
                     'ramp_delta_kw':delta,'ramp_excess_kw':max(abs(delta)-10,0),
                     'ramp_transition_valid':float(i>0),'supported_window':float(i%2==0),
                     'forecast_used':float(i%2==0),'fallback_used':float(i%2!=0)})
        previous=r['grid_kw']
    return pd.DataFrame(rows)


class AdapterTests(unittest.TestCase):
    def test_original_six_files_unchanged(self):
        identity,ref=t.assert_engine_unchanged();self.assertEqual(len(identity['legacy_code_sha256']),6)
    def test_physics_controller_panel_preserved(self):
        p=t.temporal_plan();_,ref=t.references()
        for k in ['plant','battery_base','control','scenarios','methods']:
            self.assertEqual(p[k],ref['plan'][k])
    def test_counts(self):
        p=t.temporal_plan();self.assertEqual(len(p['methods'])*len(p['scenarios']),105)
        self.assertEqual(len(p['methods'][:18]),18);self.assertEqual(p['calendar_days'],61)
        self.assertEqual(p['expected_test_issues'],3134)
    def test_all_three_seeds(self):
        p=t.temporal_plan()
        for f in {m['family'] for m in p['methods'][:18]}:
            self.assertEqual({m['seed'] for m in p['methods'][:18] if m['family']==f},{0,1,2})
    def test_exact_minute_series(self):
        ns=t.expected_minute_times();self.assertEqual(len(ns),87840)
        self.assertTrue(np.all(np.diff(ns)==MINUTE_NS))
        self.assertEqual(str(pd.Timestamp(int(ns[43200]),tz='UTC').tz_convert(TZ)),'2026-07-01 00:00:00-07:00')
    def test_explicit_timezone(self):
        with self.assertRaises(ValueError):t.ns_from_times(['2026-06-01 00:00:00'])
    def test_ns_roundtrip(self):
        a=t.expected_minute_times()[:5]
        b=t.ns_from_times(pd.to_datetime(a,utc=True).astype(str));np.testing.assert_array_equal(a,b)
    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for x in [p,p/'revisions',p/'data/new',p/'revisions/v08_pv_bess/a']:
                with self.assertRaises(ValueError):t.validate_output(p,x,p/'e.zip',p/'data/confirmation_2026')
            t.validate_output(p,p/'revisions/v13_temporal_pv_bess',p/'e.zip',p/'data/confirmation_2026')
    def test_output_cannot_contain_archive(self):
        p=Path('/tmp/dummyproject')
        with self.assertRaises(ValueError):t.validate_output(p,p/'new',p/'new/source.zip',p/'data/new')
    def test_only_exact_forecast_time(self):
        times=t.expected_minute_times()[:20]
        d={'time_ns':times,'ghi':np.arange(20.),'issue_lookup':{int(times[10]):0},
           'method_lookup':{'model':0},'forecasts':np.array([[[11.,12.,13.,14.]]])}
        v,used=forecast_at(d,'model',9);self.assertFalse(used);np.testing.assert_equal(v,[9.]*4)
        v,used=forecast_at(d,'model',10);self.assertTrue(used);np.testing.assert_equal(v,[11,12,13,14])
    def test_persistence_does_not_use_saved_model(self):
        times=t.expected_minute_times()[:1]
        d={'time_ns':times,'ghi':np.array([123.]),'issue_lookup':{int(times[0]):0},
           'method_lookup':{'model':0},'forecasts':np.ones((1,1,4))}
        v,used=forecast_at(d,'persistence',0);self.assertFalse(used);np.testing.assert_equal(v,[123.]*4)
    def test_monthly_continuity(self):
        df=mini_trace();rs=t.period_summaries(df,Battery(),np.array(['2026-06']*10+['2026-07']*10))
        allr={r['period']:r for r in rs if r['scope']=='all'}
        self.assertEqual(allr['2026-07']['initial_energy_kwh'],allr['2026-06']['final_energy_kwh'])
        self.assertNotEqual(allr['2026-07']['initial_soc'],.5)
    def test_july_incoming_transition_retained(self):
        rs=t.period_summaries(mini_trace(),Battery(),np.array(['2026-06']*10+['2026-07']*10))
        d={r['period']:r for r in rs if r['scope']=='all'}
        self.assertEqual(d['2026-06']['ramp_transitions'],9)
        self.assertEqual(d['2026-07']['ramp_transitions'],10)
        self.assertEqual(d['2026-06+07']['ramp_transitions'],19)
    def test_raw_export_additive_but_adjustment_not_assumed(self):
        rs=t.period_summaries(mini_trace(),Battery(),np.array(['2026-06']*10+['2026-07']*10))
        d={r['period']:r for r in rs if r['scope']=='all'}
        self.assertAlmostEqual(d['2026-06']['export_kwh']+d['2026-07']['export_kwh'],d['2026-06+07']['export_kwh'])
        self.assertNotAlmostEqual(d['2026-06']['terminal_ac_adjustment_kwh']+d['2026-07']['terminal_ac_adjustment_kwh'],d['2026-06+07']['terminal_ac_adjustment_kwh'])
    def test_subsets_have_no_terminal_adjustment(self):
        rs=t.period_summaries(mini_trace(),Battery(),np.array(['2026-06']*10+['2026-07']*10))
        for r in rs:
            if r['scope']!='all':self.assertNotIn('terminal_adjusted_export_kwh',r)
    def test_declaration_does_not_change_solver_gap(self):
        self.assertEqual(t.temporal_plan()['control']['mip_rel_gap'],1e-8)
        self.assertEqual(t.temporal_plan()['control']['feasibility_tolerance_pu'],2e-6)
    def test_invalid_raw_range_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.csv'
            p.write_text('Year,DOY,MST,'+t.GHI_COLUMN+'\n2026,152,0,-99999\n')
            with self.assertRaisesRegex(ValueError,'range'):t.read_confirmed_raw(p,'2026-06')
    def test_missing_actual_minute_not_interpolated(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.csv';p.write_text('Year,DOY,MST,'+t.GHI_COLUMN+'\n2026,152,0,300\n')
            with self.assertRaisesRegex(ValueError,'coverage'):t.read_confirmed_raw(p,'2026-06')
    def test_unrelated_header_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.csv';p.write_text('Year,DOY,MST,'+t.GHI_COLUMN+',Bad\n2026,152,0,300\n')
            with self.assertRaisesRegex(ValueError,'width'):t.read_confirmed_raw(p,'2026-06')
    def test_original_and_new_archives_not_overwritten(self):
        self.assertEqual(t.references()[0]['temporal_evidence_sha256'],'1c7475f731807ec116c5f9cb931f3b19cf0be260e720ad2cb2204c0549d3f9bf')
    def test_partial_export_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'audit/temporal_campaign_complete.json',{'status':'partial','continuous_trajectories':1,'daily_trace_files':1})
            with self.assertRaises(RuntimeError):t.export_temporal(p)
    def test_no_new_model_inference_dependencies(self):
        r=(t.ROOT/'requirements.txt').read_text().lower()
        self.assertNotIn('torch',r);self.assertNotIn('cuda',r)

if __name__=='__main__':unittest.main(verbosity=2)
