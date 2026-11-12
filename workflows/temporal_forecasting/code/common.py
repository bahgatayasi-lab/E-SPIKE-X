"""Immutable identities and a fixed predictor panel. No fitting functions."""
from __future__ import annotations
import contextlib, hashlib, importlib.metadata, json, os, platform, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for d in [ROOT/'vendor/code',ROOT/'vendor/legacy_v03']:
    if str(d) not in sys.path:sys.path.insert(0,str(d))
H=[10,20,30,60]; Q=[10,50,90]; MONTHS=['2026-06','2026-07']; TZ='Etc/GMT+7'
OLD_DATA='27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581'
FEATURES=['BRBG_cloud','CDOC_cloud','CDOC_thick','CDOC_thin','x_ghi_0m','x_ghi_10m','x_ghi_20m','x_ghi_30m','x_ghi_60m']
EXPECTED={'numpy':'2.4.6','pandas':'2.2.3','pillow':'11.3.0','snntorch':'1.0.0','opencv-python-headless':'5.0.0.93'}

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def atomic_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing')
    with tmp.open('w') as f:json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def immutable(p,x):
    p=Path(p)
    if p.exists():
        if read_json(p)!=x:raise ValueError('Frozen record changed: '+str(p))
    else:atomic_json(p,x)
def atomic_npz(p,**x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing')
    with tmp.open('wb') as f:np.savez_compressed(f,**x);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    atomic_json(p.with_suffix(p.suffix+'.sha256.json'),{'sha256':digest(p)})
def load_npz(p):
    p=Path(p);side=p.with_suffix(p.suffix+'.sha256.json')
    if not side.exists() or read_json(side)['sha256']!=digest(p):raise ValueError('Cache hash mismatch: '+str(p))
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def verify_files(base,files):
    for n,h in files.items():
        p=Path(base)/n
        if not p.is_file() or digest(p)!=h:raise ValueError('Missing/changed file: '+str(p))
def source_record(p):return {'bytes':Path(p).stat().st_size,'sha256':digest(p)}

def panel():
    settings=[
      ('numeric_ghi','v03','image_numeric_snn_events_ghi_point'),
      ('numeric_cloud','v03','image_numeric_snn_events_ghi_cloud_point'),
      ('cnn_rgb','v03','image_direct_fusion_cnn_rgb_ghi_cloud_point'),
      ('cnn_events','v03','image_direct_fusion_cnn_events_ghi_cloud_point'),
      ('cnn_gate','v03','image_residual_gated_cnn_events_ghi_cloud_point'),
      ('snn_events','v03','image_direct_fusion_snn_events_ghi_cloud_point'),
      ('snn_gate','v03','image_residual_gated_snn_events_ghi_cloud_point'),
      ('snn_ungated','v03','image_residual_ungated_snn_events_ghi_cloud_point'),
      ('numeric_quantile','v03','image_numeric_snn_events_ghi_cloud_quantile'),
      ('snn_direct_quantile','v03','image_direct_fusion_snn_events_ghi_cloud_quantile'),
      ('snn_joint_quantile','v03','image_residual_gated_snn_events_ghi_cloud_quantile'),
      ('wacnn','v06','wacnn_adapted_lr0.0003'),
      ('tmmf','v06','tmmf_adapted_lr0.001'),
      ('frozen_penalty01','v06','frozen_quantile_penalty0.1'),
      ('frozen_no_penalty','v06','frozen_quantile_penalty0'),
      ('visual_withheld','v07','visual_withheld')]
    return [dict(family=f,source=s,run=f'{r}_seed{k}',seed=k) for f,s,r in settings for k in [0,1,2]]
SOURCE_DIR={'v03':'v03_gpu','v06':'v06_external_gate','v07':'v07_visual_controls'}
def run_dir(project,item):return Path(project)/'revisions'/SOURCE_DIR[item['source']]/'runs'/item['run']
def scientific_plan():
    return {'version':'0.11.0','declared_date':'2026-11-11','primary_month':'2026-06','replication_month':'2026-07',
      'author_attestation':'Author states both months were never previously used; not independently verified',
      'purpose':'Frozen same-site temporal transfer, not cross-site or newly trained generalization',
      'training':False,'new_month_calibration':False,'new_month_selection':False,'historical_validation_tolerance_wm2':.001,
      'seeds':[0,1,2],'models':panel(),'baselines':['persistence','smart_persistence'],
      'primary_rmse_contrasts':[['snn_gate','numeric_cloud'],['cnn_rgb','numeric_cloud'],['wacnn','numeric_cloud'],['frozen_no_penalty','visual_withheld']],
      'horizons':H,'bootstrap_draws':10000,'bootstrap_seed':20261111,'multiplicity_scope':'16 contrast-horizon RMSE comparisons per month; not across secondary outcomes',
      'month_boundary_policy':'Inputs may precede month; all targets must lie inside reported month',
      'input_latency':'zero publication latency assumed, unverified',
      'old_dataset_sha256':OLD_DATA,'protocol_sha256':digest(ROOT/'docs/LOCKED_PROTOCOL.md')}
def runtime():
    import torch
    r={'python':platform.python_version(),'torch':str(torch.__version__),'cuda':str(torch.version.cuda),
       'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for name in EXPECTED:
        try:r[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:r[name]=None
    return r

def configure():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)

def ensure_versions():
    r=runtime();bad={k:(r[k],v) for k,v in EXPECTED.items() if r.get(k)!=v}
    if bad:raise RuntimeError('Historical preprocessing/SNN versions required before transfer: '+str(bad))
    return r

def paths(project,source,out):
    project,source,out=map(lambda p:Path(p).resolve(),[project,source,out])
    if not project.is_dir() or not source.is_dir():raise FileNotFoundError('Project or confirmation directory is missing')
    for d in [project/'data',project/'cache']+[project/'revisions'/n for n in SOURCE_DIR.values()]+[source]:
        if out==d or out.is_relative_to(d) or d.is_relative_to(out):raise ValueError('Output overlaps original data/results: '+str(d))
    return project,source,out

@contextlib.contextmanager
def lock(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p=out/'RUNNING.lock'
    try:fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('RUNNING.lock exists. Do not run two sessions. Recover only after verifying the prior session stopped.')
    os.write(fd,json.dumps({'pid':os.getpid(),'unix_time':time.time()}).encode());os.close(fd)
    try:yield
    finally:p.unlink(missing_ok=True)
