"""Audit the extracted ASI cache and form an exact 90-minute common-image cohort.

Reads each candidate JPEG once, records SHA256 and decode status, stores 64x64
uint8 grayscale/RGB frames once. It does not alter or publish the original images.
Run where the full Drive cache is mounted. Missing/corrupt frames are reported.
The filename clock is an explicit input assumption, not proven acquisition latency.
"""
from __future__ import annotations
import argparse,hashlib,io,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

PAT=re.compile(r'^(\d{14})_11\.jpg$',re.I)

def window_index(frame_times,issue_times,window=9):
    times=pd.DatetimeIndex(frame_times).as_unit('ns');issues=pd.DatetimeIndex(issue_times).as_unit('ns')
    lookup={int(t):i for i,t in enumerate(times.asi8)};valid=[];indices=[]
    for j,t in enumerate(issues.asi8):
        ix=[lookup.get(int(t-(window-k)*600*10**9),-1) for k in range(window+1)]
        if min(ix)>=0:valid.append(j);indices.append(ix)
    return np.asarray(valid,dtype=np.int64),np.asarray(indices,dtype=np.int64).reshape(-1,window+1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--image-root',required=True);p.add_argument('--tabular',required=True)
    p.add_argument('--out',required=True);p.add_argument('--filename-timezone',required=True)
    p.add_argument('--window',type=int,default=9);p.add_argument('--image-size',type=int,default=64)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    with np.load(args.tabular,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    paths=sorted(Path(args.image_root).glob('**/*_11.jpg'))
    if not paths:raise FileNotFoundError('No camera-11 images found; check mounted cache path')
    rows=[];gray=[];rgb=[];ts=[];seen={}
    for n,path in enumerate(paths):
        match=PAT.match(path.name)
        if match is None:continue
        time=pd.Timestamp(pd.to_datetime(match[1],format='%Y%m%d%H%M%S')).tz_localize(args.filename_timezone).tz_convert('UTC')
        row={'relative_path':str(path.relative_to(args.image_root)),'timestamp':str(time),'status':'ok'}
        try:
            raw=path.read_bytes();row['bytes']=len(raw);row['sha256']=hashlib.sha256(raw).hexdigest()
            if time in seen:
                if seen[time]!=row['sha256']:raise ValueError(f'Conflicting image bytes at {time}')
                row['status']='identical duplicate';rows.append(row);continue
            with Image.open(io.BytesIO(raw)) as im:
                im.load();row.update(width=im.width,height=im.height,mode=im.mode)
                gray.append(np.asarray(im.convert('L').resize((args.image_size,)*2,Image.Resampling.BILINEAR),dtype=np.uint8))
                rgb.append(np.asarray(im.convert('RGB').resize((args.image_size,)*2,Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1))
            ts.append(time);seen[time]=row['sha256']
        except ValueError:raise
        except Exception as e:row['status']='decode_error';row['error']=str(e)
        rows.append(row)
        if (n+1)%500==0:print('Decoded',n+1,'of',len(paths),flush=True)
    pd.DataFrame(rows).to_csv(out/'image_inventory.csv.gz',index=False)
    if not ts:raise RuntimeError('No decoded images')
    selected,ix=window_index(ts,pd.to_datetime(data['issue_ns'],utc=True),args.window)
    if not len(selected):raise RuntimeError('No exact image windows; inspect clock assumptions and inventory')
    old_n=len(data['X']);sample_keys=['X','Y','R','split','issue_ns','clear_now','clear_future']
    result={k:(v[selected] if k in sample_keys else v) for k,v in data.items()}
    used=np.unique(ix);reindex=np.full(len(ts),-1,dtype=np.int64);reindex[used]=np.arange(len(used))
    result.update(frames_gray=np.stack(gray)[used],frames_rgb=np.stack(rgb)[used],window_indices=reindex[ix],
                  frame_ns=pd.DatetimeIndex(ts).as_unit('ns').asi8[used])
    np.savez_compressed(out/'image_matched.npz',**result)
    report={'raw_files_examined':len(rows),'decoded_unique_frames':len(ts),'decoded_frames_used':len(used),
            'decode_errors':sum(r['status']=='decode_error' for r in rows),'input_tabular_samples':old_n,
            'image_matched_samples':len(selected),'excluded_missing_exact_windows':old_n-len(selected),
            'window_event_frames':args.window,'required_raw_frames':args.window+1,
            'filename_timezone_assumption':args.filename_timezone,'image_processing_latency':'unverified',
            'split_counts':dict(zip(*[a.tolist() for a in np.unique(result['split'],return_counts=True)])),
            'dataset_sha256':hashlib.sha256((out/'image_matched.npz').read_bytes()).hexdigest(),
            'status':'offline file/timestamp audit; not physical sensor or publication-latency validation'}
    (out/'image_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    for split in ['train','validation','calibration','test']:
        if not np.any(result['split']==split):raise RuntimeError('Empty split '+split+'; dataset not ready for training')
if __name__=='__main__':main()
