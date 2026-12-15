"""FallVision: baseline de clasificación por vídeo, sin etiquetas por frame."""
import argparse, re, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'datasets'/'fallvision'
NAMES='nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle'.split()
FPS=30
FEATURES=[f'{n}_{s}' for n in NAMES for s in ('x','y','relative_x','relative_y','observed','interpolated')]

def group_id(vid):
    return re.sub(r'_resized|_anonymized|\s*-\s*copy','',Path(vid).stem.lower())

def features(d,w,h):
    if d.track_id.nunique()!=1 or d.duplicated('sample').any(): raise ValueError('Se esperaba un único track')
    d=d.sort_values('time_s'); t=d.time_s.to_numpy(float)
    if not np.isfinite(t).all() or not (np.diff(t)>0).all() or w<=0 or h<=0: raise ValueError('Tiempo o dimensiones inválidos')
    if len(t)<3: raise ValueError('Track demasiado corto')
    # Nearest sampled pose on a regular clock; never fill long holes.
    clock=np.arange(int(np.floor((t[-1]-t[0])*FPS+1e-6))+1)/FPS+t[0]
    right=np.searchsorted(t,clock).clip(0,len(t)-1); left=(right-1).clip(0,len(t)-1)
    idx=np.where(abs(t[left]-clock)<=abs(t[right]-clock),left,right)
    close=abs(t[idx]-clock)<=0.04
    xy=np.stack([d[[n+'_x_norm' for n in NAMES]].to_numpy(float),d[[n+'_y_norm' for n in NAMES]].to_numpy(float)],axis=-1)[idx]
    obs=d[[n+'_observed' for n in NAMES]].to_numpy()[idx].astype(bool)&close[:,None]
    interp=d[[n+'_interpolated' for n in NAMES]].to_numpy()[idx].astype(bool)&close[:,None]
    valid=(obs|interp)&np.isfinite(xy).all(2)&(xy>=0).all(2)&(xy<=1).all(2)
    obs&=valid; interp&=valid
    # Coordinates in common image-height units for geometry, global motion retained.
    xy[:,:,0]*=w/h
    xy=np.where(valid[:,:,None],xy,0.)
    torso=[5,6,11,12]; count=valid[:,torso].sum(1)
    center=xy[:,torso].sum(1)/np.maximum(count[:,None],1)
    rel=np.where((valid&(count[:,None]>=2))[:,:,None],xy-center[:,None,:],0.)
    f=np.concatenate([xy,rel,obs[:,:,None],interp[:,:,None]],axis=2).reshape(len(clock),-1).astype('float32')
    if not np.isfinite(f).all() or not valid.any(): raise ValueError('Features inválidas')
    return f

def split(df):
    # Select deterministic grouped partitions with class/posture proportions close to target.
    strata=df.category+'_'+df.posture; levels=sorted(strata.unique()); global_p=strata.value_counts(normalize=True).reindex(levels,fill_value=0).to_numpy()
    best=None
    for seed in range(42,142):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed).split(df,groups=df.group))
        sub=df.iloc[b]; u,v=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed).split(sub,groups=sub.group))
        parts=[a,b[u],b[v]]
        if any(df.iloc[p].label.nunique()!=2 for p in parts): continue
        score=sum(abs(len(p)/len(df)-target)+np.abs(strata.iloc[p].value_counts(normalize=True).reindex(levels,fill_value=0).to_numpy()-global_p).sum() for p,target in zip(parts,[.7,.15,.15]))
        if best is None or score<best[0]: best=(score,parts)
    if best is None: raise ValueError('No se pudo dividir por grupos con ambas clases')
    result=np.empty(len(df),dtype='<U10')
    for p,name in zip(best[1],['train','val','test']): result[p]=name
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--origen',type=Path,default=BASE/'limpieza_v1'/'todo');p.add_argument('--catalogo',type=Path,default=BASE/'metadata'/'videos_catalogo.csv');p.add_argument('--salida',type=Path,default=BASE/'dataset_baseline');p.add_argument('--muestra-zip',type=Path);args=p.parse_args()
    cat=pd.read_csv(args.catalogo); reports=pd.read_csv(args.origen/'videos.csv'); assert not cat.video_id.duplicated().any() and not reports.video_id.duplicated().any()
    df=reports.query("status == 'candidate' and candidates == 1").merge(cat[['video_id','width','height','label','category','posture']],on=['video_id','label','category','posture'],how='left',validate='one_to_one')
    if df[['width','height']].isna().any().any(): raise ValueError('Catálogo incompleto')
    df=df.sort_values('video_id').reset_index(drop=True); df['group']=df.video_id.map(group_id)
    if args.muestra_zip:
        z=zipfile.ZipFile(args.muestra_zip); samples={}
        for n in z.namelist():
            if n.endswith('.csv'):
                d=pd.read_csv(z.open(n)); samples[d.video_id.iloc[0]]=d
        df=df[df.video_id.isin(samples)].reset_index(drop=True)
    else: df['split']=split(df)
    arrays=[]; errors=[]; kept=[]
    for i,r in enumerate(df.itertuples(index=False),1):
        try:
            d=samples[r.video_id] if args.muestra_zip else pd.read_csv((args.origen/'tracks'/Path(r.video_id)).with_suffix('.csv'))
            if set(d.video_id)!={r.video_id}: raise ValueError('ID de vídeo incorrecto')
            f=features(d,r.width,r.height); arrays.append(f); kept.append(i-1)
        except Exception as e: errors.append({'video_id':r.video_id,'error':str(e)})
        if i%100==0: print(i,'/',len(df),'errores',len(errors),flush=True)
    if args.muestra_zip:
        print('Prueba:',len(arrays),'secuencias', [a.shape for a in arrays], 'errores:',errors); return int(bool(errors))
    if errors: print(errors[:10]); raise SystemExit('Hay errores; no se guarda un dataset parcial')
    if not arrays: raise ValueError('Sin secuencias')
    df=df.iloc[kept].copy(); lengths=np.array([len(a) for a in arrays],dtype='int64'); x=np.zeros((len(arrays),lengths.max(),len(FEATURES)),dtype='float32')
    for i,a in enumerate(arrays): x[i,:len(a)]=a
    assert df.groupby('group').split.nunique().max()==1
    args.salida.mkdir(parents=True,exist_ok=True); df['length']=lengths; df.to_csv(args.salida/'manifest.csv',index=False)
    np.savez_compressed(args.salida/'dataset.npz',X=x,lengths=lengths,y=df.label.to_numpy('int64'),split=df.split.to_numpy(dtype=str),video_id=df.video_id.to_numpy(dtype=str),features=np.array(FEATURES))
    summary={'shape':list(x.shape),'fps':FPS,'counts':df.groupby(['split','label']).size().unstack(fill_value=0).to_dict(),'grouping':'basename without resized/anonymized/copy; participant unknown','labels':'clip-level weak labels'}
    (args.salida/'resumen.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(summary)
    return 0
if __name__=='__main__': raise SystemExit(main())
