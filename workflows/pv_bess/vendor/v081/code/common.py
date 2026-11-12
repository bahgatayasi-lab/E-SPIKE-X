from __future__ import annotations
import hashlib, json, os, platform, sys, time, uuid
from pathlib import Path
import numpy as np
import pandas as pd
import scipy

VERSION='0.8.1'
DATASET_SHA='27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581'
TZ='Etc/GMT+7'
MINUTE_NS=60_000_000_000
HORIZONS=[10,20,30,60]
GHI_COLUMN='Global CMP22 (vent/cor) [W/m^2]'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temp.open('w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def environment():
    return {'python':platform.python_version(),'numpy':np.__version__,
            'pandas':pd.__version__,'scipy':scipy.__version__,
            'platform':platform.system(),'machine':platform.machine()}


def code_identity():
    base=Path(__file__).resolve().parent
    return {p.name:sha256(p) for p in sorted(base.glob('*.py'))}


def log(text):
    print(time.strftime('%Y-%m-%d %H:%M:%S')+' | '+text,flush=True)


class CampaignLock:
    """Exclusive token file. Recovery is explicit and only for a stopped runtime.

    Drive/FUSE is not a distributed lock service. Never run two Colab runtimes
    against the same output, even when this best-effort guard is enabled.
    """
    def __init__(self,out,recover=False):
        self.path=Path(out)/'audit'/'RUNNING.json';self.recover=recover
        self.token=uuid.uuid4().hex
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists():
            previous=read_json(self.path)
            samehost=previous.get('hostname')==platform.node()
            active=False
            if samehost:
                try:os.kill(int(previous['pid']),0);active=True
                except ProcessLookupError:pass
                except PermissionError:active=True
            if active or not self.recover:
                raise RuntimeError('Existing execution lock. Do not run a second session. '
                    'Only after confirming the old runtime is stopped, enable RECOVER_STALE_LOCK. '
                    +str(previous))
            backup=self.path.with_name('recovered_lock_'+str(time.time_ns())+'.json')
            os.replace(self.path,backup)
        payload={'token':self.token,'pid':os.getpid(),'hostname':platform.node(),
                 'created_utc':pd.Timestamp.now(tz='UTC').isoformat()}
        with self.path.open('x',encoding='utf-8') as f:json.dump(payload,f)
        return self
    def __exit__(self,*exc):
        if self.path.exists() and read_json(self.path).get('token')==self.token:self.path.unlink()
