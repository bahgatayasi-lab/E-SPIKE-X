"""Audited new-month sources. No model scoring or distribution-based selection."""
from __future__ import annotations
import calendar,csv,io,json,os,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from common import *
from audit_and_prepare import decode_time,resolve_duplicates,CLOUD_MAP,CLOUDS
from validation_core import causal_asof,targets_by_time
from solar_reference import clear_ghi,apparent_zenith
from prepare_images import window_index
GHI='Global CMP22 (vent/cor) [W/m^2]'
TRAILING=['Globe Temp [deg C]','Natural Wet Bulb Temp [deg C]','Psychom Wet Bulb Temp [deg C]','Wet Bulb Globe Temp [deg C]']
PAT=re.compile(r'^(\d{14})_11\.jpg$',re.I)

def inventory(source):
    source=Path(source);files={};missing=[]
    for month in MONTHS:
        y,m=map(int,month.split('-'));base=source/month
        for kind,prefix in [('ghi','GHI'),('cloud','ASI_meta_cloud')]:
            candidates=[p for p in (base/'csv').glob('*.csv') if re.fullmatch(rf'{prefix}-0?{m}-{y}\.csv',p.name)]
            if len(candidates)!=1:missing.append(f'{month}: need exactly one {prefix} CSV; found {len(candidates)}')
            else:files[str(candidates[0].relative_to(source))]={'kind':kind,'month':month}
        for day in range(1,calendar.monthrange(y,m)[1]+1):
            p=base/'zips'/f'{y:04d}{m:02d}{day:02d}.zip'
            if not p.is_file():missing.append(str(p.relative_to(source)))
            else:files[str(p.relative_to(source))]={'kind':'daily_zip','month':month}
    context=source/'2026-06/zips/20260531.zip'
    if context.is_file():files[str(context.relative_to(source))]={'kind':'context_zip','month':'2026-05'}
    return files,missing

def read_source(path,kind,month):
    """Read required positions explicitly; accept only a verified unused trailing suffix."""
    path=Path(path);needed=['Year','DOY','MST']+([GHI] if kind=='ghi' else list(CLOUD_MAP))
    old=read_json(ROOT/'docs/ghi_legacy_header.json')
    records=[];widths={};short=0
    with path.open(newline='',encoding='utf-8-sig') as f:
        r=csv.reader(f);header=next(r)
        if any(header.count(n)!=1 for n in needed):raise ValueError('Missing/duplicate required header in '+str(path))
        idx=[header.index(n) for n in needed]
        allowed={len(header)}
        suffix_ok=kind=='ghi' and header==old+TRAILING
        if suffix_ok:allowed.add(len(old))
        for n,row in enumerate(r,1):
            widths[str(len(row))]=widths.get(str(len(row)),0)+1
            if len(row) not in allowed or len(row)<=max(idx):raise ValueError(f'Malformed CSV row {path.name}:{n}; width {len(row)} header {len(header)}')
            if len(row)<len(header):short+=1
            records.append([row[i] for i in idx])
    d=pd.DataFrame(records,columns=needed)
    for c in needed:d[c]=pd.to_numeric(d[c],errors='raise')
    d['source_file']=path.name;d['source_data_row']=np.arange(1,len(d)+1)
    d['observed_at']=decode_time(d,TZ)
    local=d.observed_at.dt.tz_convert(TZ)
    if not (local.dt.strftime('%Y-%m')==month).all():raise ValueError('Source contents outside filename month '+path.name)
    if kind=='ghi':
        d=d.rename(columns={GHI:'ghi'});values=['ghi'];d['valid']=np.isfinite(d.ghi)&(d.ghi.abs()<9000)
    else:
        d=d.rename(columns=CLOUD_MAP);values=CLOUDS;d['valid']=np.isfinite(d[values]).all(1)&d[values].ge(0).all(1)&d[values].le(100).all(1)
    invalid=d.loc[~d.valid].copy();dup=int(d.observed_at.duplicated().sum())
    d,removed=resolve_duplicates(d,values)
    for c in values:d.loc[~d.valid,c]=np.nan
    report={'file':path.name,'kind':kind,'month':month,'bytes':path.stat().st_size,'sha256':digest(path),'records':len(records),
       'header_fields':len(header),'row_width_counts':widths,'accepted_missing_unused_suffix_rows':short,
       'unused_suffix_names':TRAILING if short else [],'unique_timestamps':len(d),'duplicates_removed':dup,'invalid_records':len(invalid),
       'first_local':str(d.observed_at.iloc[0].tz_convert(TZ)),'last_local':str(d.observed_at.iloc[-1].tz_convert(TZ)),
       'observed_days':int(d.observed_at.dt.tz_convert(TZ).dt.date.nunique())}
    if kind=='ghi':
        y,m=map(int,month.split('-'));start=pd.Timestamp(f'{month}-01',tz=TZ)
        end=start+pd.offsets.MonthBegin(1);expected=pd.date_range(start,end,freq='min',inclusive='left').tz_convert('UTC')
        report['missing_calendar_minutes']=len(expected.difference(pd.DatetimeIndex(d.observed_at)))
    return d,report,removed,invalid

def tabular(ghi,clouds,month):
    issues=pd.DatetimeIndex(clouds.loc[clouds.observed_at.dt.tz_convert(TZ).dt.strftime('%Y-%m')==month,'observed_at'])
    m=targets_by_time(issues,ghi,horizons=H,tolerance='0s')
    for lag in [0,10,20,30,60]:
        a=causal_asof(issues-pd.Timedelta(minutes=lag),ghi,['ghi'],max_age='10min')
        m[f'x_ghi_{lag}m']=a.ghi.to_numpy();m[f'input_time_{lag}m']=a.observed_at.to_numpy();m[f'input_age_{lag}m']=a.age_seconds.to_numpy()
    a=causal_asof(issues,clouds,CLOUDS,max_age='10min')
    for c in CLOUDS:m[c]=a[c].to_numpy()
    m['cloud_time']=a.observed_at.to_numpy();m['clear_now']=clear_ghi(issues);m['zenith']=apparent_zenith(issues)
    for h in H:m[f'clear_{h}m']=clear_ghi(issues+pd.Timedelta(minutes=h))
    m['R']=abs(m.x_ghi_0m-m.x_ghi_10m)
    finite=np.isfinite(m[FEATURES+[f'y_{h}m' for h in H]]).all(axis=1)
    daylight=(m.x_ghi_0m>10)&(m.zenith<85)
    end=(pd.Timestamp(month+'-01',tz=TZ)+pd.offsets.MonthBegin(1)).tz_convert('UTC')
    inside=issues+pd.Timedelta(minutes=60)<end
    m['eligible']=finite&daylight&inside
    m['exclusion_reason']=np.select([~finite,~daylight,~inside],['missing_invalid_input_or_target','not_daylight','target_crosses_month_boundary'],default='')
    return m

def archive_cache(source,out,relative,info):
    """CRC all archive members; decode camera11; never extract paths from ZIP."""
    p=Path(source)/relative;key=fingerprint(relative)[:16];dest=Path(out)/'cache/days'/key;dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'complete.json';npz=dest/'frames.npz'
    if marker.exists():
        rec=read_json(marker)
        if rec['source_sha256']!=info['sha256']:raise ValueError('Source archive changed')
        verify_files(dest,rec['artifacts']);return npz
    names=[];times=[];gray=[];rgb=[];rows=[];seen={};errors=[]
    with zipfile.ZipFile(p) as z:
        bad=z.testzip()
        if bad is not None:raise ValueError('Archive CRC failed: '+relative+' member '+bad)
        for zi in sorted(z.infolist(),key=lambda x:x.filename):
            match=PAT.fullmatch(Path(zi.filename).name)
            if not match:continue
            stamp=pd.Timestamp(pd.to_datetime(match[1],format='%Y%m%d%H%M%S')).tz_localize(TZ).tz_convert('UTC')
            day=stamp.tz_convert(TZ).strftime('%Y%m%d')
            if day!=p.stem:raise ValueError('Image day differs from archive name '+zi.filename)
            if zi.file_size>30_000_000:raise ValueError('Unexpected camera image size')
            raw=z.read(zi);sha=__import__('hashlib').sha256(raw).hexdigest()
            ns=int(stamp.value)
            if ns in seen:
                if seen[ns]!=sha:raise ValueError('Conflicting camera11 image bytes at '+str(stamp))
                continue
            seen[ns]=sha
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load();width,height=im.size
                    if (width,height)!=(1536,1536):raise ValueError('Camera geometry differs from historical 1536x1536: '+zi.filename)
                    g=np.asarray(im.convert('L').resize((64,64),Image.Resampling.BILINEAR),np.uint8)
                    r=np.asarray(im.convert('RGB').resize((64,64),Image.Resampling.BILINEAR),np.uint8).transpose(2,0,1)
            except ValueError:raise
            except Exception as e:errors.append({'member':zi.filename,'error':str(e)});continue
            times.append(ns);gray.append(g);rgb.append(r);names.append(zi.filename)
            rows.append(dict(member=zi.filename,issue_time=str(stamp),sha256=sha,bytes=len(raw),width=width,height=height))
    if errors:atomic_json(dest/'decode_errors.json',errors);raise ValueError('Decode failure; preserve sources and inspect '+str(dest/'decode_errors.json'))
    if not times:raise ValueError('No decodable camera11 images: '+relative)
    atomic_npz(npz,frame_ns=np.asarray(times,np.int64),frames_gray=np.stack(gray),frames_rgb=np.stack(rgb))
    pd.DataFrame(rows).to_csv(dest/'inventory.csv',index=False)
    rec={'source_relative_path':relative,'source_sha256':info['sha256'],'decoded_frames':len(times),'crc_all_members':'passed',
         'artifacts':{n:digest(dest/n) for n in ['frames.npz','frames.npz.sha256.json','inventory.csv']}}
    atomic_json(marker,rec);print('IMAGE CACHE',relative,len(times),flush=True);return npz

def prepare(source,out):
    source,out=Path(source),Path(out);locked=read_json(out/'audit/source_lock.json')
    verify_files(source,{n:v['sha256'] for n,v in locked['new_sources'].items()})
    marker=out/'audit/preparation_complete.json'
    if marker.exists():
        result=read_json(marker);verify_files(out,result['artifacts']);return result
    ghi=[];cloud=[];reports=[];dups=[];invalid=[]
    for rel,v in locked['new_sources'].items():
        if v['kind'] not in ['ghi','cloud']:continue
        d,a,r,b=read_source(source/rel,v['kind'],v['month']);reports.append(a);dups.extend(r)
        invalid.extend(b.to_dict('records'));(ghi if v['kind']=='ghi' else cloud).append(d)
    ghi=pd.concat(ghi).sort_values('observed_at').reset_index(drop=True)
    cloud=pd.concat(cloud).sort_values('observed_at').reset_index(drop=True)
    (out/'data').mkdir(exist_ok=True)
    ghi.to_csv(out/'data/ghi_verified.csv.gz',index=False)
    cloud.to_csv(out/'data/clouds_verified.csv.gz',index=False)
    pd.DataFrame(dups).to_csv(out/'audit/duplicate_resolutions.csv',index=False)
    pd.DataFrame(invalid).to_csv(out/'audit/invalid_records.csv',index=False)
    atomic_json(out/'audit/source_quality.json',reports)
    caches=[]
    for rel,v in locked['new_sources'].items():
        if v['kind'] in ['daily_zip','context_zip']:caches.append(load_npz(archive_cache(source,out,rel,v)))
    frames={k:np.concatenate([d[k] for d in caches]) for k in ['frame_ns','frames_gray','frames_rgb']}
    order=np.argsort(frames['frame_ns']);frames={k:v[order] for k,v in frames.items()}
    if len(np.unique(frames['frame_ns']))!=len(frames['frame_ns']):raise ValueError('Cross-archive duplicate camera timestamps')
    summaries=[];artifacts={}
    for month in MONTHS:
        m=tabular(ghi,cloud,month);candidates=m.loc[m.eligible].copy().reset_index(drop=True)
        valid,windows=window_index(pd.to_datetime(frames['frame_ns'],utc=True),pd.to_datetime(candidates.issue_time,utc=True))
        eligible_times=set(pd.DatetimeIndex(candidates.issue_time.iloc[valid]).as_unit('ns').asi8)
        misses=m.eligible&~pd.DatetimeIndex(m.issue_time).as_unit('ns').isin(pd.to_datetime(list(eligible_times),utc=True))
        m.loc[misses,'eligible']=False;m.loc[misses,'exclusion_reason']='missing_exact_camera11_history'
        m.to_csv(out/f'data/candidates_{month}.csv.gz',index=False)
        s=candidates.iloc[valid].reset_index(drop=True)
        if len(s)==0:raise ValueError('No eligible common samples for '+month)
        if int(frames['frame_ns'][windows].min())<=locked['historical_target_support_end_ns']:
            raise ValueError('New input support overlaps historical target support')
        if pd.DatetimeIndex(pd.to_datetime(s.input_time_60m,utc=True)).as_unit('ns').asi8.min()<=locked['historical_target_support_end_ns']:
            raise ValueError('New numerical support overlaps historical targets')
        if not set(pd.DatetimeIndex(s.issue_time).tz_convert(TZ).strftime('%Y-%m'))=={month}:raise ValueError('Month leak')
        x=s[FEATURES].to_numpy(np.float32);x[:,:4]/=100.;x[:,4:]/=1200.
        used=np.unique(windows);mapping=np.full(len(frames['frame_ns']),-1,dtype=np.int64);mapping[used]=np.arange(len(used))
        data={'X':x,'Y':s[[f'y_{h}m' for h in H]].to_numpy(np.float32),'R':s.R.to_numpy(np.float32),
              'split':np.repeat(month,len(s)),'issue_ns':pd.DatetimeIndex(s.issue_time).as_unit('ns').asi8,
              'feature_names':np.array(FEATURES),'horizons':np.array(H),'clear_now':s.clear_now.to_numpy(float),
              'clear_future':s[[f'clear_{h}m' for h in H]].to_numpy(float),
              'window_indices':mapping[windows],**{k:v[used] for k,v in frames.items()}}
        if (data['frame_ns'][data['window_indices']][:,-1]!=data['issue_ns']).any():raise AssertionError('Noncausal image windows')
        f=out/f'data/common_{month}.npz';atomic_npz(f,**data);s.to_csv(out/f'data/manifest_{month}.csv.gz',index=False)
        summaries.append({'month':month,'cloud_issue_candidates':len(m),'common_samples':len(s),
            'observed_issue_days':int(s.issue_time.dt.tz_convert(TZ).dt.date.nunique()),'excluded':m.loc[~m.eligible,'exclusion_reason'].value_counts().to_dict(),
            'dataset_sha256':digest(f),'score_computed':False})
    for f in (out/'data').iterdir():artifacts[str(f.relative_to(out))]=digest(f)
    for n in ['source_quality.json','duplicate_resolutions.csv','invalid_records.csv']:artifacts['audit/'+n]=digest(out/'audit'/n)
    result={'scope':'Source QC and fixed cohort only. No forecasts scored.','months':summaries,'artifacts':artifacts}
    atomic_json(marker,result);print(json.dumps(summaries,indent=2),flush=True);return result
