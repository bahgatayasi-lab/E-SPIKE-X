"""Self-tests must pass before the real campaign. No real-data tuning here."""
from __future__ import annotations
import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
import pandas as pd
from physics import Plant,Battery,BatteryState,pv_ac_kw,terminal_adjustment
from mpc import MPC,planning_blocks
from common import MINUTE_NS,TZ,atomic_json,sha256,read_json,CampaignLock
from prepare import fixed_plan,clean_minute_records,regular_replay,parse_predictions
from replay import simulate_day,audit_trace,forecast_at,run_trajectory,export_evidence,frame_from_trace


def synthetic_data(days=2):
    n=days*1440;idx=np.arange(n)
    start=pd.Timestamp('2026-01-01',tz=TZ).tz_convert('UTC').value
    t=start+idx*MINUTE_NS
    ghi=800*np.maximum(np.sin((idx%1440-360)*np.pi/720),0)
    ghi[(idx%1440>=700)&(idx%1440<750)]*=.3
    issues=np.arange(400,n-60,100);issues=issues[issues%10==0]
    forecasts=np.stack([ghi[issues+h] for h in [10,20,30,60]],axis=1)[None]
    mask=np.zeros(n,dtype=bool)
    for i in issues:mask[i:i+10]=True
    return dict(time_ns=t,ghi=ghi,pv_kw=pv_ac_kw(ghi),issue_ns=t[issues],
        forecasts=forecasts,supported=mask,issue_lookup={int(t[i]):j for j,i in enumerate(issues)},
        method_lookup={'numeric_cloud_seed0':0})


class PhysicsTests(unittest.TestCase):
    def test_pv_zero_negative_and_limits(self):
        a=pv_ac_kw([-3,0,10,100,800,1200,2000])
        self.assertEqual(a[0],0);self.assertEqual(a[1],0)
        self.assertTrue(((a>=0)&(a<=1000)).all());self.assertTrue((np.diff(a)>=-1e-7).all())
    def test_pv_matches_pvwatts_equations(self):
        for g in [100,400,1000,1600]:
            tc=20+25*g/800;pdc=1200*g/1000*(1-.004*(tc-25))*.86;z=pdc/(1000/.96)
            eta=.96/.9637*(-.0162*z-.0059/z+.9858)
            self.assertAlmostEqual(float(pv_ac_kw(g)),min(1000,max(0,eta*pdc)),places=10)
    def test_nonfinite_ghi_rejected_before_clipping(self):
        for x in [np.nan,np.inf,-np.inf]:
            with self.assertRaises(ValueError):pv_ac_kw([x])
    def test_charge(self):
        s=BatteryState();r=s.step(900,400)
        self.assertEqual(r['charge_kw'],500);self.assertEqual(r['grid_kw'],400)
        self.assertEqual(r['discharge_kw'],0);self.assertGreater(s.energy_kwh,250)
    def test_discharge(self):
        s=BatteryState();r=s.step(0,400)
        self.assertEqual(r['discharge_kw'],400);self.assertEqual(r['grid_kw'],400)
        self.assertEqual(r['charge_kw'],0);self.assertLess(s.energy_kwh,250)
    def test_capacity_and_power_constraints(self):
        s=BatteryState()
        for _ in range(100):s.step(1000,0)
        self.assertAlmostEqual(s.soc,.8)
        r=s.step(1000,0);self.assertEqual(r['curtailed_kw'],1000)
        for _ in range(100):s.step(0,1000)
        self.assertAlmostEqual(s.soc,.2)
        r=s.step(0,1000);self.assertEqual(r['shortfall_kw'],1000)
    def test_random_energy_balance(self):
        s=BatteryState();e0=s.energy_kwh;pvsum=g=c=loss=0.;rng=np.random.default_rng(31)
        for _ in range(1000):
            pv=float(rng.uniform(0,1000));r=s.step(pv,float(rng.uniform(0,1000)))
            pvsum+=pv/60;g+=r['grid_kw']/60;c+=r['curtailed_kw']/60;loss+=r['loss_kwh']
            self.assertEqual(min(r['charge_kw'],r['discharge_kw']),0)
            self.assertLessEqual(r['charge_kw'],pv)
        self.assertAlmostEqual(e0+pvsum-g-c-loss,s.energy_kwh,places=8)
    def test_terminal_depletion_not_hidden(self):
        b=Battery();self.assertAlmostEqual(terminal_adjustment(250,b),0)
        self.assertAlmostEqual(terminal_adjustment(200,b),-50/np.sqrt(.9))
        self.assertAlmostEqual(terminal_adjustment(300,b),50*np.sqrt(.9))
    def test_invalid_battery(self):
        with self.assertRaises(ValueError):Battery(capacity_kwh=0)
        with self.assertRaises(ValueError):Battery(eta_roundtrip=1.1)
        with self.assertRaises(ValueError):BatteryState(energy_kwh=40)
        with self.assertRaises(ValueError):BatteryState().step(-1,2)
        with self.assertRaises(ValueError):BatteryState().step(1,2,0)


class MPCTests(unittest.TestCase):
    def test_dark(self):
        r=MPC().solve(np.zeros(6),250,0)
        np.testing.assert_allclose(r['target_kw'],0,atol=1e-6)
        np.testing.assert_allclose(r['planned_energy_kwh'],250,atol=1e-6)
    def test_constant(self):
        r=MPC().solve(np.full(6,400.),250,400)
        np.testing.assert_allclose(r['target_kw'],400,atol=1e-5)
        self.assertLess(r['max_feasibility_residual_pu'],1e-7)
    def test_unavoidable_drop_is_feasible_and_explicit(self):
        r=MPC().solve(np.zeros(6),100,900)
        self.assertGreater(r['planned_shortfall_kwh']+r['ramp_slack_sum_kw'],0)
        self.assertTrue((r['planned_energy_kwh']>=100-1e-6).all())
    def test_all_scenarios_extreme_forecasts(self):
        for sc in fixed_plan()['scenarios']:
            b=Battery(capacity_kwh=sc['capacity_kwh'],power_kw=sc['power_kw'])
            m=MPC(b,sc['ramp_kw_per_min'])
            for pattern in [[1000,0,1000,0,1000,0],[0,1000,0,1000,0,1000]]:
                r=m.solve(pattern,b.capacity_kwh*.5,500)
                self.assertTrue((r['target_kw']>=0).all());self.assertTrue((r['target_kw']<=1000).all())
                self.assertTrue((np.minimum(r['planned_charge_kw'],r['planned_discharge_kw'])<1e-5).all())
    def test_invalid_mpc_input(self):
        with self.assertRaises(ValueError):MPC().solve([1,2],250,0)
        with self.assertRaises(ValueError):MPC().solve([0]*6,90,0)
    def test_planning_interpolation_constant(self):
        np.testing.assert_allclose(planning_blocks(500,[500]*4),float(pv_ac_kw(500)))
    def test_midpoint_target_mean(self):
        r=MPC().solve([600]*6,250,200)
        self.assertAlmostEqual(float(r['target_kw'].mean()),(200+r['grid_endpoints_kw'][0])/2,places=10)


class DataTests(unittest.TestCase):
    def test_duplicate_invalid_replaced(self):
        d=pd.DataFrame({'time_ns':[0,0,MINUTE_NS],'ghi':[400,-99999,500]})
        result,a=clean_minute_records(d);self.assertEqual(result.ghi.iloc[0],400);self.assertEqual(len(a),1)
    def test_conflicting_duplicate_rejected(self):
        with self.assertRaises(ValueError):clean_minute_records(pd.DataFrame({'time_ns':[0,0],'ghi':[400,401]}))
    def test_minute_gap_rejected(self):
        d=synthetic_data(1);f=pd.DataFrame({'time_ns':d['time_ns'],'ghi':d['ghi']}).drop(500)
        with self.assertRaises(ValueError):regular_replay(f,d['issue_ns'])
    def test_invalid_actual_rejected(self):
        d=synthetic_data(1);f=pd.DataFrame({'time_ns':d['time_ns'],'ghi':d['ghi']});f.loc[500,'ghi']=np.nan
        with self.assertRaises(ValueError):regular_replay(f,d['issue_ns'])
    def test_only_exact_forecasts(self):
        d=synthetic_data();i=400
        p,used=forecast_at(d,'numeric_cloud_seed0',i);self.assertTrue(used)
        p,used=forecast_at(d,'numeric_cloud_seed0',i-10);self.assertFalse(used)
        np.testing.assert_array_equal(p,[d['ghi'][i-10]]*4)
    def test_no_future_measured_information_for_plan(self):
        d=synthetic_data();e=synthetic_data();e['ghi'][401:]=0
        for index in [390,400]:
            a,ua=forecast_at(d,'numeric_cloud_seed0',index);b,ub=forecast_at(e,'numeric_cloud_seed0',index)
            np.testing.assert_array_equal(a,b);self.assertEqual(ua,ub)
    def test_model_targets_must_match(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'p.csv';times=np.array([pd.Timestamp('2026-01-01',tz='UTC').value])
            frame={'issue_time':['2026-01-01T00:00:00+00:00'],'split':['test']}
            for h in [10,20,30,60]:frame[f'y_{h}m']=[10.];frame[f'prediction_{h}m']=[12.]
            pd.DataFrame(frame).to_csv(p,index=False)
            parse_predictions(p,times,np.ones((1,4))*10)
            with self.assertRaises(ValueError):parse_predictions(p,times,np.ones((1,4))*15)
    def test_exactly_105_trajectories(self):
        p=fixed_plan();self.assertEqual(len(p['methods'])*len(p['scenarios']),105)


class ReplayTests(unittest.TestCase):
    def test_full_day_integrated_controls(self):
        d=synthetic_data(1);p=fixed_plan();sc=p['scenarios'][0]
        for method in [p['methods'][0],p['methods'][-2],p['methods'][-1]]:
            s=dict(energy_kwh=250.,previous_grid_kw=0.,next_index=0)
            tr,end=simulate_day(d,method,sc,s,0);audit_trace(tr,sc,s,end,0,d['time_ns'])
            self.assertEqual(len(tr['values']),1440)
    def test_identical_forecasts_identical_mpc_response(self):
        d=synthetic_data(1);p=fixed_plan();method=p['methods'][0];sc=p['scenarios'][0]
        d['forecasts'][:]=np.stack([np.repeat(d['ghi'][i],4) for i in range(400,len(d['ghi'])-60,100)])[None]
        init=dict(energy_kwh=250.,previous_grid_kw=0.,next_index=0)
        tr,_=simulate_day(d,method,sc,init,0)
        pers=p['methods'][-3];tr2,_=simulate_day(d,pers,sc,init,0)
        np.testing.assert_allclose(tr['values'][:,:16],tr2['values'][:,:16],atol=1e-7)
    def test_resume_day_boundary_reproduces_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d=synthetic_data(2);p=fixed_plan();sc=p['scenarios'][0];method=p['methods'][-2]
            lock={'identity':'synthetic'}
            run_trajectory(d,lock,root/'full',sc,method)
            run_trajectory(d,lock,root/'resumed',sc,method,max_days=1)
            run_trajectory(d,lock,root/'resumed',sc,method)
            a=root/'full/runs/primary/reactive';b=root/'resumed/runs/primary/reactive'
            self.assertEqual((a/'metrics.csv').read_text(),(b/'metrics.csv').read_text())
            pz=next((b/'days').glob('*.npz'));pz.write_bytes(pz.read_bytes()+b'corruption')
            with self.assertRaises(RuntimeError):run_trajectory(d,lock,root/'resumed',sc,method)
    def test_mpc_resume_exact_with_carried_soc(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d=synthetic_data(2);p=fixed_plan();sc=p['scenarios'][0];method=p['methods'][0]
            lock={'identity':'synthetic_mpc'}
            run_trajectory(d,lock,root/'full',sc,method)
            run_trajectory(d,lock,root/'resumed',sc,method,max_days=1)
            run_trajectory(d,lock,root/'resumed',sc,method)
            a=root/'full/runs/primary'/method['id'];b=root/'resumed/runs/primary'/method['id']
            self.assertEqual((a/'metrics.csv').read_text(),(b/'metrics.csv').read_text())
            last=sorted((b/'days').glob('*.json'))[-1]
            prior=sorted((b/'days').glob('*.json'))[0]
            self.assertEqual(read_json(last)['initial_state'],read_json(prior)['final_state'])

    def test_incomplete_not_exported(self):
        with tempfile.TemporaryDirectory() as t:
            atomic_json(Path(t)/'audit/campaign_complete.json',{'trajectories_completed':104})
            with self.assertRaises(RuntimeError):export_evidence(t)
    def test_live_duplicate_session_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            with CampaignLock(t):
                with self.assertRaises(RuntimeError):
                    with CampaignLock(t,recover=True):pass

if __name__=='__main__':unittest.main(verbosity=2)
