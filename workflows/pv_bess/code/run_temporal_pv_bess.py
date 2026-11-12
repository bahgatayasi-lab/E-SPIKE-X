#!/usr/bin/env python3
"""CPU-only driver. Stages: inventory, prepare, run, report, export, all."""
from __future__ import annotations
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(var,'1')
import bootstrap
from bootstrap import ROOT
import argparse, subprocess, sys, traceback
from pathlib import Path
import pandas as pd
from common import CampaignLock, atomic_json, log, sha256, environment, read_json
from temporal_operational import (prepare_temporal, verify_and_report, export_temporal,
    load_prepared, run_trajectory, references, validate_output, assert_engine_unchanged, package_identity)


def discover_archive(project):
    identity,_=references()
    choices=[project/'revisions'/x/'reports/E_SPIKE_X_v11_Temporal_Confirmation_Evidence.zip'
             for x in ['v11_1_temporal_confirmation','v11_temporal_confirmation']]
    found=[p for p in choices if p.is_file()]
    if not found:raise FileNotFoundError('Completed temporal evidence not found. Expected: '+str(choices))
    matching=[p for p in found if sha256(p)==identity['temporal_evidence_sha256']]
    if not matching:raise RuntimeError('Existing evidence archives differ from reviewed archive; do not rebuild or replace silently')
    return matching[0]


def inventory(project,source,archive):
    ident,_=references();missing=[]
    items=[archive,project/'revisions/v08_pv_bess/audit/locked_plan.json']
    items += [project/'revisions/v08_pv_bess/execution_code'/n for n in ident['legacy_code_sha256']]
    for mo in ['2026-06','2026-07']:
        # The reviewed source lock records these original names; no fuzzy guessing.
        items.append(source/mo/'csv'/f'GHI-{mo[5:]}-2026.csv')
    for p in items:
        if not p.is_file():missing.append(str(p))
    result={'status':'ready_for_preparation' if not missing else 'incomplete_do_not_run',
            'files_required':len(items),'missing':missing,'temporal_archive':str(archive),
            'new_model_training':False,'gpu_required':False,'operational_scores_computed':False}
    print(__import__('json').dumps(result,indent=2),flush=True)
    if missing:raise FileNotFoundError('Required frozen sources are missing; do not reupload sky images')
    return result


def selftests(out):
    files=[ROOT/'vendor/v081/tests/test_pv_bess.py',ROOT/'tests/test_temporal_adapter.py']
    summaries=[]
    for i,p in enumerate(files):
        result=subprocess.run([sys.executable,'-u',str(p)],capture_output=True,text=True)
        dest=out/'audit'/f'selftests_{i+1}.log';dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(result.stdout+'\n'+result.stderr)
        if result.returncode:raise RuntimeError('Tests failed: '+str(dest)+'\n'+result.stderr[-4000:])
        summaries.append({'test':str(p.relative_to(ROOT)),'sha256':sha256(p),'log_sha256':sha256(dest)})
    atomic_json(out/'audit/selftests_passed.json',{'status':'passed','test_suites':summaries,
        'environment':environment(),'package_identity':package_identity()})
    log('SELF-TESTS PASS: frozen simulator and temporal adapter')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--source',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--stage',choices=['inventory','prepare','run','report','export','all'],default='all')
    p.add_argument('--recover-stale-lock',action='store_true')
    a=p.parse_args();project=a.project.resolve();source=(a.source or project/'data/confirmation_2026').resolve()
    archive=(a.archive or discover_archive(project)).resolve();out=(a.out or project/'revisions/v13_temporal_pv_bess').resolve()
    validate_output(project,out,archive,source);assert_engine_unchanged()
    if a.stage=='inventory':inventory(project,source,archive);return
    out.mkdir(parents=True,exist_ok=True)
    try:
        with CampaignLock(out,a.recover_stale_lock):
            inventory(project,source,archive);selftests(out)
            lock=prepare_temporal(project,archive,source,out)
            if a.stage in ['run','all']:
                data=load_prepared(out);count=0
                for sc in lock['plan']['scenarios']:
                    for method in lock['plan']['methods']:
                        count+=1;log(f'TRAJECTORY {count}/105: {sc["name"]}/{method["id"]}; 61 continuous days')
                        run_trajectory(data,lock,out,sc,method)
                verify_and_report(out,lock)
            elif a.stage in ['report','export']:
                verify_and_report(out,lock)
            if a.stage in ['all','export']:export_temporal(out)
    except BaseException as exc:
        atomic_json(out/'audit/last_failure.json',{'stage':a.stage,'type':type(exc).__name__,
            'message':str(exc),'traceback':traceback.format_exc(),'utc':pd.Timestamp.now(tz='UTC').isoformat()})
        log('STOPPED safely: '+str(exc));raise

if __name__=='__main__':main()
