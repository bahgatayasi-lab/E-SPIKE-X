#!/usr/bin/env python3
"""CLI: CPU-only PV-BESS replay; no model training, weights, or image download."""
from __future__ import annotations
import argparse, os, sys, traceback, shutil, subprocess
from pathlib import Path
# Limit BLAS oversubscription; no CUDA or torch is required.
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(var,'1')
from common import *
from prepare import preparation
from replay import load_prepared,run_trajectory,summarize_campaign,export_evidence


def verify_selftests(out):
    root=Path(__file__).resolve().parents[1]
    test=root/'tests/test_pv_bess.py'
    if not test.is_file():
        raise RuntimeError('Keep the complete execution package, including tests/')
    log('SELF-TESTS: physics, MILP, temporal matching, conservation and recovery')
    result=subprocess.run([sys.executable,'-u',str(test)],capture_output=True,text=True)
    destination=Path(out)/'audit/selftests.log'
    destination.parent.mkdir(exist_ok=True,parents=True)
    destination.write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Self-tests failed; see '+str(destination)+'\n'+result.stderr[-2500:])
    atomic_json(Path(out)/'audit/selftests_passed.json',
        {'code':code_identity(),'test_sha256':sha256(test),'environment':environment(),
         'test_log_sha256':sha256(destination),'status':'passed'})
    log('SELF-TESTS PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--stage',choices=['prepare','run','export','all'],default='all')
    p.add_argument('--recover-stale-lock',action='store_true',
                   help='Only after verifying the other runtime has stopped; cannot steal a live same-host lock')
    args=p.parse_args();out=args.out or args.project/'revisions/v08_pv_bess'
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    try:
        with CampaignLock(out,args.recover_stale_lock):
            verify_selftests(out)
            lock=preparation(args.project,out)
            # Preserve exact executable source, independent of transient /content.
            snap=out/'execution_code';snap.mkdir(exist_ok=True)
            for src in Path(__file__).resolve().parent.glob('*.py'):
                target=snap/src.name
                if target.exists() and sha256(src)!=sha256(target):raise RuntimeError('Execution snapshot differs')
                if not target.exists():shutil.copyfile(src,target)
            docs=Path(__file__).resolve().parents[1]/'docs'
            if docs.exists():
                dest=out/'execution_docs';dest.mkdir(exist_ok=True)
                for src in docs.glob('*'):
                    if src.is_file():shutil.copyfile(src,dest/src.name)
            if args.stage in ['run','all']:
                data=load_prepared(out);expected=105;completed=0
                for scenario in lock['plan']['scenarios']:
                    for method in lock['plan']['methods']:
                        log(f'TRAJECTORY {completed+1}/{expected}: {scenario["name"]}/{method["id"]}')
                        run_trajectory(data,lock,out,scenario,method)
                        completed+=1
                summarize_campaign(out,lock)
            if args.stage in ['export','all']:
                # Revalidate all final commitments before packaging even on export-only rerun.
                if args.stage=='export':summarize_campaign(out,lock)
                export_evidence(out)
    except BaseException as exc:
        atomic_json(out/'audit/last_failure.json',{'error_type':type(exc).__name__,
             'message':str(exc),'traceback':traceback.format_exc(),
             'stage':args.stage,'time_utc':pd.Timestamp.now(tz='UTC').isoformat()})
        log('STOPPED: '+str(exc));raise

if __name__=='__main__':main()
