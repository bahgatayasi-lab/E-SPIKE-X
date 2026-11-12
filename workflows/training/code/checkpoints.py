"""Atomic epoch-boundary checkpoints with integrity and compatibility checks.

Files contain plain Python values and tensors and load with weights_only=True.
Resume reproducibility is tested on the same CPU/software setup, not promised
across hardware or PyTorch versions. Remote/FUSE atomicity is not guaranteed.
"""
from __future__ import annotations
import hashlib, json, os, platform, random, tempfile
from pathlib import Path
import numpy as np
import torch

SCHEMA_VERSION=1

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value

def rng_state(generator):
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':{'kind':n[0],'keys':n[1].tolist(),'pos':n[2],'has_gauss':n[3],'cached_gaussian':n[4]},
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader_generator':generator.get_state()}

def restore_rng(state,generator):
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n['kind'],np.asarray(n['keys'],dtype=np.uint32),n['pos'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(state['torch']);generator.set_state(state['loader_generator'])
    if state['cuda']:
        if not torch.cuda.is_available():raise ValueError('CUDA checkpoint cannot resume its exact RNG state on CPU')
        torch.cuda.set_rng_state_all(state['cuda'])

def atomic_save(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.tmp-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(cpu_tree(payload),f);f.flush();os.fsync(f.fileno())
        # Check readability before replacing the previous complete checkpoint.
        check=torch.load(tmp,map_location='cpu',weights_only=True)
        if check.get('schema_version')!=SCHEMA_VERSION:raise ValueError('Bad checkpoint schema')
        os.replace(tmp,path)
        digest=sha256_file(path)
        side=path.with_suffix(path.suffix+'.sha256')
        fd2,tmp2=tempfile.mkstemp(prefix=side.name+'.tmp-',dir=path.parent)
        with os.fdopen(fd2,'w') as f:f.write(digest+'\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp2,side)
        try:
            dfd=os.open(path.parent,os.O_DIRECTORY);os.fsync(dfd);os.close(dfd)
        except (AttributeError,OSError):pass
        return digest
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load_checked(path,expected_dataset=None,expected_config=None):
    path=Path(path);side=path.with_suffix(path.suffix+'.sha256')
    if not side.exists():raise ValueError('Missing checkpoint checksum; refusing unchecked load')
    if sha256_file(path)!=side.read_text().strip():raise ValueError('Checkpoint checksum mismatch')
    p=torch.load(path,map_location='cpu',weights_only=True)
    if p.get('schema_version')!=SCHEMA_VERSION:raise ValueError('Unsupported schema')
    if expected_dataset is not None and p['dataset_id']!=expected_dataset:raise ValueError('Dataset fingerprint mismatch')
    if expected_config is not None and p['scientific_config_hash']!=fingerprint(expected_config):raise ValueError('Scientific configuration mismatch')
    return p

def make_payload(model,optimizer,scheduler,generator,*,epoch,best_epoch,best_val,bad_epochs,
                 config,dataset_id,scalers,history):
    return {'schema_version':SCHEMA_VERSION,'model_state':model.state_dict(),
            'optimizer_state':optimizer.state_dict(),'scheduler_state':scheduler.state_dict(),
            'rng_state':rng_state(generator),'epoch':int(epoch),'best_epoch':int(best_epoch),
            'best_validation_loss':float(best_val),'bad_epochs':int(bad_epochs),
            'scientific_config':config,'scientific_config_hash':fingerprint(config),
            'dataset_id':dataset_id,'scalers':scalers,'history':history,
            'versions':{'python':platform.python_version(),'torch':str(torch.__version__),
                        'numpy':str(np.__version__),'cuda':str(torch.version.cuda)},
            'resume_scope':'epoch boundary, same implementation and software/device setup'}
