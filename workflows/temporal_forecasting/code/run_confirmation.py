"""Read-only historical models + new outcomes; locked phased temporal evaluation."""
from __future__ import annotations
import argparse,json,os,shutil,sys,traceback,zipfile
from pathlib import Path
from common import *
from prepare_confirmation import inventory

def code_hashes():
    return {str(p.relative_to(ROOT)):digest(p) for d in ['code','vendor','vendor_v07','docs'] for p in sorted((ROOT/d).rglob('*')) if p.is_file() and p.suffix in ['.py','.md','.json']}

def scan(project,source,out):
    new,missing=inventory(source);historical={};records=[]
    for item in panel():
        rd=run_dir(project,item)
        for n in ['best.pt','best.pt.sha256','config.json','predictions_validation.csv']:
            p=rd/n
            if not p.is_file():missing.append(str(p))
            else:historical[str(p.relative_to(project))]={'kind':'model_source'}
        if item['source']=='v03' and 'quantile' in item['run']:
            p=rd/'predictions_calibration.csv'
            if not p.is_file():missing.append(str(p))
            else:historical[str(p.relative_to(project))]={'kind':'april_calibration'}
        if item['source']=='v06':
            p=rd/'evaluation.json'
            if not p.is_file():missing.append(str(p))
            else:historical[str(p.relative_to(project))]={'kind':'frozen_calibration_or_evaluation_record'}
    for rel in ['revisions/v03_gpu/image_cohort/image_matched.npz','revisions/v06_external_gate/audit/selection.json','revisions/v06_external_gate/flow_cache/flow_manifest.json','revisions/v06_external_gate/flow_cache/flow_pairs.npz']:
        if not (project/rel).is_file():missing.append(rel)
        else:historical[rel]={'kind':'historical_preflight_source'}
    rec={'status':'ready_for_lock' if not missing else 'incomplete_do_not_score','new_source_count':len(new),'historical_source_count':len(historical),
         'missing':missing,'new_source_names':list(new),'new_values_read':False}
    atomic_json(out/'audit/inventory.json',rec)
    print(json.dumps(rec,indent=2),flush=True)
    return new,historical,missing

def freeze(project,source,out,device):
    from frozen_inference import code_compatibility,historical_calibration
    new,history,missing=scan(project,source,out)
    if missing:raise RuntimeError('Required files are missing. Finish upload; no partial-month scoring is allowed. See audit/inventory.json')
    # No new GHI values or pixels are read here: hashes only.
    for rel,v in new.items():v.update(source_record(source/rel))
    for rel,v in history.items():v.update(source_record(project/rel))
    common=project/'revisions/v03_gpu/image_cohort/image_matched.npz'
    if digest(common)!=OLD_DATA:raise ValueError('Historical dataset fingerprint differs')
    selection=read_json(project/'revisions/v06_external_gate/audit/selection.json')
    if selection['selection_split']!='validation' or selection['choices']!={'tmmf_adapted':.001,'wacnn_adapted':.0003}:raise ValueError('Frozen external model selection differs')
    for item in panel():
        rd=run_dir(project,item);c=read_json(rd/'config.json')['scientific_config'];code_compatibility(c,item['source'])
        if digest(rd/'best.pt')!=(rd/'best.pt.sha256').read_text().strip():raise ValueError('Model checksum failed '+item['run'])
        cal=historical_calibration(project,item)
        immutable(out/'audit/calibration_frozen'/f'{item["run"]}.json',cal or {'status':'point_model'})
        dest=out/'source_metadata'/item['run'];dest.mkdir(parents=True,exist_ok=True)
        for n in ['config.json','best.pt.sha256']:
            p=dest/n
            if p.exists() and digest(p)!=digest(rd/n):raise ValueError('Snapshot already differs')
            if not p.exists():shutil.copy2(rd/n,p)
    with np.load(common,allow_pickle=False) as zz:old_support_end=int(zz['issue_ns'].max()+60*60_000_000_000)
    plan={'historical_target_support_end_ns':old_support_end,'scientific_plan':scientific_plan(),'runtime':ensure_versions(),'device':device,'code_hashes':code_hashes(),
          'new_sources':new,'historical_sources':history}
    immutable(out/'audit/source_lock.json',plan)
    print('LOCKED: 48 checkpoints, both monthly source sets, previous calibration. No new scores.',flush=True)

def verify_lock(project,source,out,device):
    p=out/'audit/source_lock.json'
    if not p.is_file():raise RuntimeError('Run lock stage first')
    rec=read_json(p)
    if rec['scientific_plan']!=scientific_plan() or rec['code_hashes']!=code_hashes():raise ValueError('Protocol or code changed after lock')
    if rec['runtime']!=ensure_versions() or rec['device']!=device:raise ValueError('Runtime changed after lock; do not mix environments')
    verify_files(project,{n:v['sha256'] for n,v in rec['historical_sources'].items()})
    verify_files(source,{n:v['sha256'] for n,v in rec['new_sources'].items()})
    return rec

def export(out):
    out=Path(out);rec=read_json(out/'audit/completion.json');verify_files(out,rec['artifacts'])
    if rec['new_month_model_evaluations']!=96:raise ValueError('Incomplete inference')
    # Include audit, metadata, detailed predictions and manuscript tables; exclude raw imagery/weights/cache.
    paths=[]
    for d in ['audit','source_metadata','predictions','baselines','reports','data','logs']:
        for p in (out/d).rglob('*'):
            if p.is_file() and 'batches' not in p.parts and p.suffix not in ['.npz','.zip'] and '.writing' not in p.name and not p.name.endswith('.npz.sha256.json') and p.name not in ['status.json','last_failure.json']:paths.append(p)
    dest=out/'reports/E_SPIKE_X_v11_Temporal_Confirmation_Evidence.zip';tmp=dest.with_suffix('.writing.zip')
    manifest={str(p.relative_to(out)):digest(p) for p in paths}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(out)))
        for d in ['code','docs']:
            for p in (ROOT/d).rglob('*'):
                if p.is_file() and p.suffix in ['.py','.md','.json']:
                    name='execution_'+str(p.relative_to(ROOT));z.write(p,name);manifest[name]=digest(p)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2));z.writestr('SCOPE.txt','Frozen temporal evaluation; source weights and raw images excluded. Results require independent audit before manuscript claims.\n')
    os.replace(tmp,dest);print('EVIDENCE_ZIP='+str(dest),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--stage',choices=['inventory','lock','verify','prepare','infer','report','export'],required=True);ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=ap.parse_args();project,source,out=paths(a.project,a.source,a.out)
    with lock(out):
        try:
            atomic_json(out/'audit/status.json',{'stage':a.stage,'status':'running'})
            if a.stage=='inventory':
                _,_,missing=scan(project,source,out)
                if missing:raise RuntimeError('Inventory incomplete. Upload missing files and rerun. No data scoring performed.')
            elif a.stage=='lock':configure();freeze(project,source,out,a.device)
            else:
                configure();verify_lock(project,source,out,a.device)
                if a.stage=='verify':
                    from frozen_inference import historic_verify;historic_verify(project,out,a.device)
                elif a.stage=='prepare':
                    if not (out/'audit/historical_compatibility_complete.json').exists():raise RuntimeError('Historical compatibility must pass before new-cohort preparation')
                    from prepare_confirmation import prepare;prepare(source,out)
                elif a.stage=='infer':
                    from frozen_inference import infer_all;infer_all(project,out,a.device)
                elif a.stage=='report':
                    from report_confirmation import report;report(out)
                else:export(out)
            atomic_json(out/'audit/status.json',{'stage':a.stage,'status':'complete'})
        except Exception as e:
            atomic_json(out/'audit/last_failure.json',{'stage':a.stage,'error':str(e),'traceback':traceback.format_exc()})
            atomic_json(out/'audit/status.json',{'stage':a.stage,'status':'failed'});raise
if __name__=='__main__':main()
