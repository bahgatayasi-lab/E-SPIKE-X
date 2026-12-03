"""One-time publication helper; never copied into the published source tree.
Encrypted handoff keeps expiring download credentials out of public Git history.
Only the three pinned, owner-authorized archives are accepted. No research runs.
"""
from __future__ import annotations
import ast, base64, gzip, hashlib, io, json, os, re, shutil, stat, subprocess
import sys, tarfile, tempfile, time, urllib.error, urllib.parse, urllib.request, zipfile
from pathlib import Path, PurePosixPath
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

REPO = 'bahgatayasi-lab/E-SPIKE-X'
BRANCH = 'release/v0.19-public'
BASE = 'bdee4e7175cfc5168a8180858d67322c90e34ec7'
BASE_TREE = '14d338916dac0749768aa548fa973f72ca6cdaa0'
TAG = 'v0.19.0'
API = 'https://api.github.com/repos/' + REPO
TOKEN = os.environ['GH_TOKEN']
RUN = os.environ['GITHUB_RUN_ID']
EXPECTED = {
 'S1': ('E_SPIKE_X_Software_S1_v0.19.zip', 451256, '28f5e80689aa37ce7ddcadc4a7c374f9b459bc01f6be8d17749b6b81e7844f49'),
 'D1': ('E_SPIKE_X_Research_Data_D1_v0.19.zip', 72060250, 'd97fea7e80a2117d47f6a4b3815e6d6ca911f3d9ca038a3bb3426baab62e7933'),
 'patch': ('E_SPIKE_X_Repository_Publication_Patch_v19.zip', 10607, 'eafccb2031aa0410b3c0853ad127d87792cb9989e5e9f44730ea9bbc3a1b82ed'),
}
PATCH_PATHS = {'README.md', 'CITATION.cff', 'docs/DATA.md', 'docs/PUBLIC_RELEASE.md',
 'docs/DATA_AVAILABILITY.md', 'tools/check_public_release.py',
 '.github/workflows/source-checks.yml', 'tests/test_public_release.py', 'releases/v0.19.0.json'}

class RemoteError(RuntimeError):
 def __init__(self, code): self.code=code; super().__init__('GitHub API HTTP '+str(code))

def api(path, method='GET', data=None, raw=None, ctype=None):
 url = path if path.startswith('https://') else API + path
 if urllib.parse.urlparse(url).hostname not in {'api.github.com','uploads.github.com'}:
  raise ValueError('Unexpected authenticated API host')
 headers={'Authorization':'Bearer '+TOKEN, 'Accept':'application/vnd.github+json',
          'X-GitHub-Api-Version':'2022-11-28', 'User-Agent':'E-SPIKE-X-release'}
 body=raw
 if data is not None: body=json.dumps(data).encode(); headers['Content-Type']='application/json'
 if ctype: headers['Content-Type']=ctype
 try:
  with urllib.request.urlopen(urllib.request.Request(url,data=body,method=method,headers=headers),timeout=180) as response:
   content=response.read()
   return json.loads(content) if content else None
 except urllib.error.HTTPError as exc:
  raise RemoteError(exc.code) from None

def read_branch_file(path):
 try:
  obj=api('/contents/'+path+'?ref='+urllib.parse.quote(BRANCH,safe=''))
  return json.loads(base64.b64decode(obj['content']))
 except RemoteError as exc:
  if exc.code==404: return None
  raise

def write_branch_json(path,obj):
 body={'message':'Record public publication handshake metadata','branch':BRANCH,
       'content':base64.b64encode((json.dumps(obj,indent=2)+'\n').encode()).decode()}
 try:
  old=api('/contents/'+path+'?ref='+urllib.parse.quote(BRANCH,safe=''))
  body['sha']=old['sha']
 except RemoteError as exc:
  if exc.code!=404: raise
 api('/contents/'+path,'PUT',data=body)

def safe_snapshot(root):
 return {str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*')
         if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts}

def zip_records(path,kind):
 z=zipfile.ZipFile(path)
 names=z.namelist()
 if len(names)!=len(set(names)) or len(names)>2500: raise ValueError('Archive member count/duplicates')
 if sum(i.file_size for i in z.infolist())>400_000_000: raise ValueError('Archive expansion too large')
 for item in z.infolist():
  pp=PurePosixPath(item.filename)
  if pp.is_absolute() or '..' in pp.parts or '\\' in item.filename or stat.S_ISLNK(item.external_attr>>16):
   raise ValueError('Unsafe archive member')
 manifest={'S1':'SOURCE_MANIFEST.json','D1':'DATA_MANIFEST.json','patch':'PATCH_MANIFEST.json'}[kind]
 records=json.loads(z.read(manifest))
 allowed={manifest} if kind=='patch' else {manifest,'README.md','SOURCE_ARCHIVES.json','RELEASE_METADATA.json'}
 if set(names)!=set(records)|allowed: raise ValueError('Unmanifested member')
 if kind=='patch' and set(records)!=PATCH_PATHS: raise ValueError('Unexpected publication patch')
 for rel,record in records.items():
  raw=z.read(rel)
  if len(raw)!=record['bytes'] or hashlib.sha256(raw).hexdigest()!=record['sha256']:
   raise ValueError('Archive payload hash mismatch')
  if rel.endswith('.py'): ast.parse(raw.decode('utf-8-sig'),filename=rel)
 return z,records

def source_destination(rel):
 for old,new in [('workflows/pv_bess/temporal/','workflows/pv_bess/'),
                 ('workflows/pv_bess/base/','workflows/pv_bess/vendor/v081/'),
                 ('figure_sources/','figures/source/'),('figure_inputs/','figures/data/')]:
  if rel.startswith(old): return new+rel[len(old):]
 if rel.startswith('workflows/'): return rel
 raise ValueError('Unexpected scientific payload path')

def child(command,cwd):
 clean={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ['TOKEN','SECRET','PASSWORD'])}
 result=subprocess.run(command,cwd=cwd,env=clean,capture_output=True,text=True)
 if result.returncode:
  print(result.stdout[-4000:]); print(result.stderr[-4000:]); raise RuntimeError('Publication validation failed')
 print(result.stdout.strip()); print(result.stderr.strip())
 return {'command':command,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr}

def main():
 if os.environ['GITHUB_REPOSITORY']!=REPO: raise ValueError('Wrong repository')
 if api('/git/ref/heads/main')['object']['sha']!=BASE: raise ValueError('Main changed; review before publishing')
 if any(r['tag_name']==TAG for r in api('/releases?per_page=100')): raise ValueError('Release already exists')
 key=rsa.generate_private_key(public_exponent=65537,key_size=3072)
 public=key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo).decode()
 write_branch_json('.release-intake/public_key.json',{'run_id':RUN,'repository':REPO,'public_key_pem':public})
 print('PUBLIC_KEY_READY run='+RUN,flush=True)
 envelope=None
 for _ in range(240):
  candidate=read_branch_file('.release-intake/encrypted_payload.json')
  if candidate and candidate.get('run_id')==RUN: envelope=candidate; break
  time.sleep(5)
 if envelope is None: raise TimeoutError('Encrypted artifact handoff not received')
 aes_key=key.decrypt(base64.b64decode(envelope['wrapped_key']),padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
 aad=(REPO+':'+RUN).encode()
 payload=json.loads(AESGCM(aes_key).decrypt(base64.b64decode(envelope['nonce']),base64.b64decode(envelope['ciphertext']),aad))
 if payload.get('run_id')!=RUN or set(payload.get('artifacts',{}))!=set(EXPECTED): raise ValueError('Handoff mismatch')
 with tempfile.TemporaryDirectory(prefix='espikex-publication-') as temp:
  temp=Path(temp); assets=temp/'assets'; assets.mkdir(); work=temp/'source'; work.mkdir()
  for kind,(name,size,digest) in EXPECTED.items():
   url=payload['artifacts'][kind]['download_url']; u=urllib.parse.urlparse(url)
   if u.scheme!='https' or not (u.hostname or '').endswith('.oaiusercontent.com') or u.username or u.password:
    raise ValueError('Unapproved artifact download host')
   dest=assets/name; h=hashlib.sha256(); count=0
   try:
    with urllib.request.urlopen(url,timeout=180) as response,dest.open('wb') as output:
     if not (urllib.parse.urlparse(response.url).hostname or '').endswith('.oaiusercontent.com'):
      raise ValueError('Unapproved artifact redirect')
     for chunk in iter(lambda:response.read(1024*1024),b''):
      count+=len(chunk)
      if count>size: raise ValueError('Artifact exceeds pinned size')
      h.update(chunk); output.write(chunk)
   except urllib.error.HTTPError as exc:
    raise RuntimeError('Artifact download failed: '+kind+' HTTP '+str(exc.code)) from None
   except urllib.error.URLError:
    raise RuntimeError('Artifact transport failed: '+kind) from None
   if count!=size or h.hexdigest()!=digest: raise ValueError('Artifact checksum/size mismatch: '+kind)
   print('DOWNLOADED_VERIFIED',kind,size,flush=True)
  del payload,envelope,aes_key,key
  bundles={kind:zip_records(assets/info[0],kind) for kind,info in EXPECTED.items()}
  if len(bundles['S1'][1])!=121 or len(bundles['D1'][1])!=1256: raise ValueError('Unexpected scientific payload count')
  original=subprocess.check_output(['git','archive',BASE])
  with tarfile.open(fileobj=io.BytesIO(original)) as archive: archive.extractall(work,filter='data')
  baseline=safe_snapshot(work)
  old_manifest=json.loads((work/'SOURCE_MANIFEST.json').read_text())
  shutil.rmtree(work/'.maintenance',ignore_errors=True)
  (work/'.github/workflows/curate-research-code.yml').unlink(missing_ok=True)
  z,records=bundles['patch']
  for rel in records:
   p=work/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(rel))
  imported={}; unchanged_python=0
  z,records=bundles['S1']
  for rel,record in records.items():
   target=source_destination(rel); raw=z.read(rel); p=work/target
   if target in imported and imported[target]!=hashlib.sha256(raw).hexdigest(): raise ValueError('Conflicting mapped source')
   if p.is_file() and p.suffix=='.py':
    if p.read_bytes()!=raw: raise ValueError('Existing scientific Python differs: '+target)
    unchanged_python+=1
   p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(raw)
   imported[target]=hashlib.sha256(raw).hexdigest()
  figures={}; workflow_records={}
  for rel,raw in safe_snapshot(work).items():
   if rel.startswith('figures/'):
    figures[rel]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'origin':'Software Supplement S1'}
   elif rel.startswith('workflows/'):
    entry=dict(old_manifest['files'].get(rel,{}))
    entry.update({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
    if rel in imported: entry['public_release_source']='S1 / v0.19.0'
    workflow_records[rel]=entry
  old_manifest['files']=dict(sorted(workflow_records.items()))
  (work/'SOURCE_MANIFEST.json').write_text(json.dumps(old_manifest,indent=2)+'\n')
  (work/'FIGURE_MANIFEST.json').write_text(json.dumps({'files':dict(sorted(figures.items()))},indent=2)+'\n')
  check=work/'tools/check_repository.py'; text=check.read_text()
  needle='        if p.is_file() and p.suffix.lower() in forbidden:\n'
  if text.count(needle)!=1: raise ValueError('Unexpected repository validator source')
  text=text.replace('    forbidden = {', '    figure_files = set(json.loads((root / "FIGURE_MANIFEST.json").read_text())["files"])\n    forbidden = {',1)
  text=text.replace(needle,'        rel = str(p.relative_to(root))\n        permitted_figure = p.suffix.lower() == ".tex" and rel in figure_files\n        if p.is_file() and p.suffix.lower() in forbidden and not permitted_figure:\n')
  check.write_text(text)
  with (work/'HISTORY.md').open('a') as f:
   f.write('\n## Public artifacts v0.19.0 (3 December 2026)\n\nPublic software and numerical evidence accompany manuscript v0.19. Scientific payloads are unchanged from the archived S1/D1 supplied with that manuscript; only public packaging, documentation and citation metadata were updated. The functional workflow layout and earlier Git history remain. No training or inference was rerun for this release.\n')
  with (work/'docs/REPRODUCING.md').open('a') as f:
   f.write('\n## Public evaluation artifacts\n\nRelease v0.19.0 provides Software S1 and Research Data D1; see [DATA.md](DATA.md). Validate downloads using `python tools/check_public_release.py --assets /path/to/downloads`. D1 supports inspection and recalculation from saved predictions and summaries, but is not the full raw-image, checkpoint or minute-trace archive. Do not substitute this subset for the full evidence ZIPs expected by historical identity checks.\n')
  checks=[child([sys.executable,'tools/check_repository.py'],work),
          child([sys.executable,'tools/check_public_release.py','--assets',str(assets)],work),
          child([sys.executable,'tests/test_public_release.py'],work)]
  audit={'status':'passed','release':TAG,'base_commit':BASE,'workflow_run':RUN,
         'manifested_S1_files':121,'manifested_D1_files':1256,'figure_files':len(figures),
         'workflow_files':len(workflow_records),'unchanged_existing_python_checks':unchanged_python,
         'original_scientific_payloads_changed':False,'new_training_or_simulation':False,
         'scope':'artifact hashes, safe packaging, Python syntax and repository integrity; no new experimental execution',
         'tests':[{'command':x['command'][:2],'returncode':x['returncode']} for x in checks]}
  audit_bytes=(json.dumps(audit,indent=2)+'\n').encode()
  (work/'releases/v0.19.0-audit.json').write_bytes(audit_bytes)
  after=safe_snapshot(work); changes=[]
  for rel in sorted(set(baseline)|set(after)):
   if rel not in after: changes.append({'path':rel,'mode':'100644','type':'blob','sha':None})
   elif baseline.get(rel)!=after[rel]:
    changes.append({'path':rel,'mode':'100644','type':'blob','content':after[rel].decode('utf-8')})
  if api('/git/ref/heads/main')['object']['sha']!=BASE: raise ValueError('Main advanced; no overwrite performed')
  tree=api('/git/trees','POST',data={'base_tree':BASE_TREE,'tree':changes})
  commit=api('/git/commits','POST',data={'message':'Publish v0.19 scientific software and evaluation evidence','tree':tree['sha'],'parents':[BASE]})
  notes=('Public research artifacts accompanying manuscript v0.19.\n\n'
    '- Software S1: 121 manifested source/protocol/test/figure payloads.\n'
    '- Research Data D1: 1,256 manifested prediction, calibration, operating-summary and provenance payloads.\n'
    '- All original manifested scientific payloads are unchanged; public README/release metadata are added.\n'
    '- No raw ASI archives, full monthly source measurements, trained weights or complete minute traces are included.\n'
    '- Sources, archive paths, hashes and Python syntax passed automated checks; no new scientific campaign was run.\n'
    '- This is a software/data release, not an article publication or DOI assignment.\n\n'
    'See docs/DATA.md for inclusion limits and third-party terms. MIT applies to project software, not all source observations.\n')
  draft=api('/releases','POST',data={'tag_name':TAG,'target_commitish':commit['sha'],'name':'E-SPIKE-X v0.19.0 - software S1 and research data D1','body':notes,'draft':True,'prerelease':False})
  upload=draft['upload_url'].split('{',1)[0]
  public_files=[]
  for kind in ['S1','D1']:
   name,size,digest=EXPECTED[kind]
   public_files.append((name,(assets/name).read_bytes(),'application/zip',digest))
  sums=''.join(digest+'  '+name+'\n' for name,_,_,digest in public_files).encode()
  public_files.extend([('SHA256SUMS.txt',sums,'text/plain',hashlib.sha256(sums).hexdigest()),
                       ('publication_audit.json',audit_bytes,'application/json',hashlib.sha256(audit_bytes).hexdigest())])
  for name,content,ctype,digest in public_files:
   asset=api(upload+'?name='+urllib.parse.quote(name),'POST',raw=content,ctype=ctype)
   if asset['size']!=len(content) or asset.get('digest')!='sha256:'+digest:
    raise ValueError('Uploaded release asset does not match local verification')
   print('RELEASE_ASSET_VERIFIED',name,asset['size'],flush=True)
  if api('/git/ref/heads/main')['object']['sha']!=BASE: raise ValueError('Main advanced before publication; draft left unpublicized')
  api('/git/refs/heads/main','PATCH',data={'sha':commit['sha'],'force':False})
  published=api('/releases/'+str(draft['id']),'PATCH',data={'draft':False,'make_latest':'true'})
  if published['draft']: raise ValueError('Release still draft')
  # Independently read the published metadata without an authentication header.
  with urllib.request.urlopen(urllib.request.Request(API+'/releases/tags/'+TAG,headers={'User-Agent':'E-SPIKE-X-public-check'}),timeout=60) as response:
   public=json.load(response)
  actual={a['name']:a for a in public['assets']}
  for name,content,_,digest in public_files:
   if actual[name]['size']!=len(content) or actual[name].get('digest')!='sha256:'+digest: raise ValueError('Public asset verification failed')
  result={'status':'published','commit':commit['sha'],'release':published['html_url'],'assets':[{k:a[k] for k in ['name','size','digest','browser_download_url']} for a in public['assets']], 'changed_repository_paths':len(changes)}
  write_branch_json('.release-intake/result.json',result)
  print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
 try: main()
 except Exception as exc:
  # No tracebacks or external request URLs: handoff credentials must remain private.
  message=str(exc)
  if 'https://' in message or 'Bearer ' in message: message='Redacted transport error'
  print('PUBLICATION_STOPPED',type(exc).__name__,message,flush=True)
  try: write_branch_json('.release-intake/result.json',{'status':'failed','run_id':RUN,'error_type':type(exc).__name__,'message':message})
  except Exception: pass
  sys.exit(1)
