"""Run v0.6 in a new persistent folder, never writing beneath v03_gpu."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,contextlib,json,sys,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from stage_data import load_common,prepare_flow,attach_flow,json_save,fit_scalers,make_loader,LEGACY
from stage_training import train_one,runtime_identity,initialize
from protocol import plan,implementation_hashes
from source_controls import verify_frozen_sources,run_controls
from evaluate_stage import select_models,evaluate
from checkpoints import fingerprint,sha256_file


def ensure_separate(source,out):
    source=Path(source).resolve();out=Path(out).resolve()
    if source==out or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Output and historical source must be separate non-nested folders')
    if not (source/'image_cohort/image_matched.npz').is_file():raise FileNotFoundError('Historical common image cohort is absent')


@contextlib.contextmanager
def local_lock(out):
    # Guards this runtime only. Do not launch another Colab runtime on the same OUT.
    import fcntl
    key=fingerprint(str(Path(out).resolve()))[:24]
    path=Path('/tmp')/f'espikex_v06_{key}.lock'
    with path.open('w') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:raise RuntimeError('A v0.6 process in this runtime already uses this output folder') from e
        try:yield
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def configure_runtime():
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def immutable_json(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('Immutable record differs: '+str(path))
    else:json_save(path,value)


def declaration(source,out,data,flow_manifest):
    specs=plan();hashes=implementation_hashes();runtime=runtime_identity()
    runtime['attention_backend']='CUDA math SDPA only; deterministic algorithms'
    for item in specs['runs']:
        c=item['config'];c['implementation_hashes']=hashes;c['runtime']=runtime
        if c['kind']=='tmmf_adapted':c['flow_cache_sha256']=flow_manifest['cache_sha256']
        if c['kind']=='gate':
            pre=source/'runs'/f"image_numeric_snn_events_ghi_cloud_quantile_seed{c['seed']}"/'best.pt'
            c['pretrained_sha256']=sha256_file(pre)
    specs.update(dataset_id=data['_dataset_id'],source_root=str(source.resolve()))
    immutable_json(out/'audit'/'declaration.json',specs)
    return specs


def preflight(source,out,data,device):
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU runtime required')
    original=verify_frozen_sources(source,data)
    immutable_json(out/'audit'/'frozen_source_provenance.json',original)
    env=runtime_identity();env['device']=device
    immutable_json(out/'audit'/'environment.json',env)
    import importlib.metadata
    if importlib.metadata.version('snntorch')!='1.0.0':raise RuntimeError('Use snntorch==1.0.0, matching the source campaign')
    # Read-back probe verifies this output path, not off-site backup or FUSE durability.
    token=out/'audit'/'write_probe.txt';token.write_text('E-SPIKE-X v0.6 disk write/read test\n')
    if token.read_text()!='E-SPIKE-X v0.6 disk write/read test\n':raise OSError('Output write/read failed')
    return {'status':'passed','source_checkpoints':original,'dataset_id':data['_dataset_id'],'environment':env}


def training_probe(source,out,data,device):
    probes=[]
    for kind in ['wacnn_adapted','tmmf_adapted','gate']:
        c=next(dict(x['config']) for x in plan()['runs'] if x['config']['kind']==kind)
        scalers=fit_scalers(data,kind)
        pre=source/'runs'/'image_numeric_snn_events_ghi_cloud_quantile_seed0'/'best.pt' if kind=='gate' else None
        model=initialize(c,scalers,device,pre,data['_dataset_id'])
        ids=np.flatnonzero(data['split']=='train')[:2];probe_config={**c,'batch_size':2}
        x,y,r,image=next(iter(make_loader(data,ids,scalers,probe_config)))
        model.train();o=model(x.to(device),image.to(device),r.to(device),scalers['r_mu'],scalers['r_std'])
        prediction=o['prediction'];truth=y.to(device)[...,None] if c['quantile'] else y.to(device)
        loss=(prediction-truth).square().mean();loss.backward()
        if not torch.isfinite(loss) or any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('Nonfinite forward/backward probe')
        probes.append({'kind':kind,'training_samples':2,'parameters':sum(p.numel() for p in model.parameters()),'status':'finite forward/backward; no optimizer step'})
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    json_save(out/'audit'/'runtime_probes.json',probes)


def evidence_zip(out):
    report=out/'reports';report.mkdir(exist_ok=True);target=report/'E_SPIKE_X_v06_External_Gate_Evidence.zip'
    tmp=target.with_suffix('.writing.zip')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.is_relative_to(report):continue
            if p.suffix.lower() in {'.json','.csv','.log','.md','.sha256'}:
                z.write(p,p.relative_to(out))
    os.replace(tmp,target);return target


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['preflight','prepare','fit','select','evaluate','export','all'],default='all')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args();ensure_separate(args.source,args.out);configure_runtime()
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'audit').mkdir(exist_ok=True)
    with local_lock(args.out):
        try:
            data=load_common(args.source/'image_cohort/image_matched.npz')
            preflight(args.source,args.out,data,args.device)
            json_save(args.out/'audit'/'status.json',{'status':'running','stage':args.stage,'pid':os.getpid()})
            if args.stage in ['preflight','all']:
                run_controls(args.source,args.out/'source_controls',data,args.device)
            if args.stage in ['prepare','all','fit','select','evaluate']:
                manifest=prepare_flow(data,args.out/'flow_cache');attach_flow(data,args.out/'flow_cache')
                declared=declaration(args.source,args.out,data,manifest)
            if args.stage in ['prepare','all']:
                training_probe(args.source,args.out,data,args.device)
            if args.stage in ['fit','all']:
                if not (args.out/'source_controls/source_controls_summary.json').is_file():raise RuntimeError('Run source-control preflight first')
                if not (args.out/'audit/runtime_probes.json').is_file():raise RuntimeError('Run prepare/probe stage first')
                for i,item in enumerate(declared['runs'],1):
                    c=item['config'];pre=None
                    if c['kind']=='gate':
                        pre=args.source/'runs'/f"image_numeric_snn_events_ghi_cloud_quantile_seed{c['seed']}"/'best.pt'
                    print(f"RUN {i}/18: {item['run']}",flush=True)
                    json_save(args.out/'audit'/'status.json',{'status':'running','stage':'fit','run':item['run'],'index':i,'total':18,'pid':os.getpid()})
                    train_one(data,args.out/'runs'/item['run'],c,args.device,pre)
            if args.stage in ['select','all']:
                select_models(args.out,declared)
            if args.stage in ['evaluate','all']:
                decision=json.loads((args.out/'audit'/'selection.json').read_text())
                evaluate(args.out,data,declared,decision,args.device)
            json_save(args.out/'audit'/'status.json',{'status':'requested_stage_completed','stage':args.stage,
                'campaign_complete':(args.out/'audit'/'evaluation_complete.json').is_file()})
            if args.stage in ['export','all']:
                print('EVIDENCE:',evidence_zip(args.out),flush=True)
        except Exception as e:
            json_save(args.out/'audit'/'last_failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
            json_save(args.out/'audit'/'status.json',{'status':'failed','stage':args.stage,'message':str(e)})
            raise
if __name__=='__main__':main()
