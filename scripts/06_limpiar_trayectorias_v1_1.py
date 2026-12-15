"""FallVision: limpieza no destructiva, sin asignar etiquetas a personas."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets' / 'fallvision'
NAMES = ('nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder '
         'left_elbow right_elbow left_wrist right_wrist left_hip right_hip '
         'left_knee right_knee left_ankle right_ankle').split()


def clean(csv_path, timing_path, meta_path, row, out, args):
    m = json.loads(meta_path.read_text(encoding='utf-8'))
    d = pd.read_csv(csv_path)
    t = pd.read_csv(timing_path).sort_values('sample')
    vid = row['video_id']
    if (m['status'] != 'ok' or m['video_id'] != vid or set(d.video_id) != {vid}
        or len(d) != m['rows'] or len(t) != m['sampled']
        or csv_path.stat().st_size != m['csv_bytes'] or timing_path.stat().st_size != m['timing_bytes']):
        raise ValueError('Metadatos o tamaños incoherentes')
    if not np.array_equal(t['sample'].to_numpy(), np.arange(len(t))) or t.frame.duplicated().any():
        raise ValueError('Índice temporal inválido')
    if not np.all(np.diff(t.timestamp_s) > 0) or not np.isfinite(t.timestamp_s).all():
        raise ValueError('Timestamp CFR inválido')
    for k in ('label','category','posture'):
        if set(d[k]) != {row[k]}: raise ValueError(f'Catálogo incoherente: {k}')
    if set(d.frame) != set(t.frame): raise ValueError('Frames incoherentes')
    det = d[d.detected == 1].copy()
    if len(det) != m['detections'] or det.frame.nunique() != m['detected_frames']:
        raise ValueError('Recuento de detecciones incoherente')
    tracked = det[det.track_id.notna()].copy()
    if tracked.duplicated(['frame','track_id']).any(): raise ValueError('Track duplicado en frame')
    use_pts = bool(m['decoder_timestamps_monotonic']) and np.isfinite(t.decoder_timestamp_s).all() and np.all(np.diff(t.decoder_timestamp_s)>0)
    t['time_s'] = t.decoder_timestamp_s - t.decoder_timestamp_s.iloc[0] if use_pts else t.timestamp_s
    t = t.set_index('frame')
    reports, sequences, links = [], [], []
    for tid, g in tracked.groupby('track_id'):
        g = g.sort_values('frame').set_index('frame')
        times = t.loc[g.index,'sample'].to_numpy()
        xs = g[[n+'_x' for n in NAMES]].to_numpy(float)
        ys = g[[n+'_y' for n in NAMES]].to_numpy(float)
        cs = g[[n+'_conf' for n in NAMES]].to_numpy(float)
        w = g.frame_width.to_numpy()[:,None]; h = g.frame_height.to_numpy()[:,None]
        valid = np.isfinite(xs)&np.isfinite(ys)&np.isfinite(cs)&(cs>=args.conf)&(cs<=1)&~((xs==0)&(ys==0))&(xs>=0)&(ys>=0)&(xs<=w)&(ys<=h)&(w>0)&(h>0)
        good = (valid.sum(1)>=6)&(valid[:,[5,6,11,12]].sum(1)>=2)
        weak = float(1-good.mean()); keep = len(g)>=3 and weak<.5
        reports.append(dict(video_id=vid,track_id=int(tid),observations=len(g),first_sample=int(times[0]),last_sample=int(times[-1]),coverage=len(g)/len(t),weak_fraction=weak,good_frames=int(good.sum()),decision='candidate' if keep else 'review',interpolated=0))
        if not keep: continue
        # Only within a single observed track. No extrapolation or automatic ID joining.
        grid = t[(t['sample']>=times[0])&(t['sample']<=times[-1])].copy()
        q = pd.DataFrame({'video_id':vid,'track_id':int(tid),'frame':grid.index,'sample':grid['sample'].to_numpy(),'time_s':grid.time_s.to_numpy(),'observed_track':grid.index.isin(g.index).astype(int),'time_basis':'decoder' if use_pts else 'CFR'})
        clock = q.time_s.to_numpy(); total = 0
        for j,n in enumerate(NAMES):
            x = pd.Series(np.where(valid[:,j],xs[:,j]/w[:,0],np.nan),index=g.index).reindex(grid.index).to_numpy(copy=True)
            y = pd.Series(np.where(valid[:,j],ys[:,j]/h[:,0],np.nan),index=g.index).reindex(grid.index).to_numpy(copy=True)
            c = pd.Series(cs[:,j],index=g.index).reindex(grid.index).to_numpy()
            observed = np.isfinite(x)&np.isfinite(y); interp = np.zeros(len(x),bool)
            ids = np.flatnonzero(observed)
            for a,b in zip(ids,ids[1:]):
                if 1 < b-a <= args.max_gap+1 and clock[b]-clock[a] <= args.max_span:
                    f=(clock[a+1:b]-clock[a])/(clock[b]-clock[a]); x[a+1:b]=x[a]+f*(x[b]-x[a]); y[a+1:b]=y[a]+f*(y[b]-y[a]); interp[a+1:b]=True
            total += int(interp.sum())
            q[n+'_x_norm']=x; q[n+'_y_norm']=y; q[n+'_conf_original']=c; q[n+'_observed']=observed.astype(int); q[n+'_interpolated']=interp.astype(int)
        reports[-1]['interpolated']=total
        sequences.append(q)
    candidates = [r for r in reports if r['decision']=='candidate']
    for a in candidates:
        for b in candidates:
            gap=b['first_sample']-a['last_sample']-1
            if 0<=gap<=args.max_gap:
                links.append(dict(video_id=vid,track_from=a['track_id'],track_to=b['track_id'],gap_samples=gap,decision='manual_review'))
    dest=(out/'tracks'/Path(vid)).with_suffix('.csv'); dest.parent.mkdir(parents=True,exist_ok=True)
    if sequences:
        tmp=dest.with_suffix('.tmp'); pd.concat(sequences,ignore_index=True).to_csv(tmp,index=False); tmp.replace(dest)
    elif dest.exists(): dest.unlink()
    return dict(video_id=vid,label=row['label'],category=row['category'],posture=row['posture'],sampled=len(t),detections=len(det),untracked=len(det)-len(tracked),tracks=len(reports),candidates=len(candidates),review_tracks=len(reports)-len(candidates),interpolated=sum(r['interpolated'] for r in reports),status='no_detection' if not len(det) else 'no_candidate' if not candidates else 'candidate_review' if len(candidates)>1 or max(r['good_frames'] for r in candidates)/len(t)<.8 else 'candidate',time_basis='decoder' if use_pts else 'CFR'),reports,links


def main():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument('--prueba',action='store_true'); mode.add_argument('--todo',action='store_true')
    p.add_argument('--origen',type=Path,default=BASE/'pose_v3'/'640_conf0.15_fps30'/'keypoints'); p.add_argument('--catalogo',type=Path,default=BASE/'metadata'/'videos_catalogo.csv'); p.add_argument('--salida',type=Path,default=BASE/'limpieza_v1'); p.add_argument('--conf',type=float,default=.3); p.add_argument('--max-gap',type=int,default=3); p.add_argument('--max-span',type=float,default=.2); args=p.parse_args()
    if not 0<=args.conf<=1 or args.max_gap<0 or args.max_span<=0: p.error('Umbrales inválidos')
    out=args.salida/('prueba' if args.prueba else 'todo'); out.mkdir(parents=True,exist_ok=True)
    if out.resolve().is_relative_to(args.origen.resolve()) or args.origen.resolve().is_relative_to(out.resolve()): p.error('Origen y salida deben ser independientes')
    cat=pd.read_csv(args.catalogo); cat=cat[(cat.status=='ok')&cat.fps.between(1,120)]
    if cat.video_id.duplicated().any(): raise ValueError('Catálogo duplicado')
    if args.prueba:
        names={'B_N_01.mp4':('no_fall','bed'),'B_N_02.mp4':('no_fall','bed'),'B_N_08.mp4':('no_fall','bed'),'B_N_104.mp4':('no_fall','bed'),'B_N_349_resized.mp4':('no_fall','bed'),'B_N_540.mp4':('fall','bed'),'C_N_99_resized.mp4':('fall','chair'),'S_M_130.mp4':('fall','standing')}
        cat=cat[cat.apply(lambda r:names.get(Path(r.video_id).name)==(r.category,r.posture),axis=1)]
    videos=[]; tracks=[]; links=[]; errors=[]
    for i,(_,r) in enumerate(cat.iterrows(),1):
        path=(args.origen/Path(r.video_id)).with_suffix('.csv')
        try:
            v,ts,ls=clean(path,path.with_suffix('.timing.csv'),path.with_suffix('.json'),r,out,args); videos.append(v); tracks.extend(ts); links.extend(ls)
        except Exception as e:
            errors.append(dict(video_id=r.video_id,error=str(e))); print('ERROR',r.video_id,e)
        if args.prueba or i%100==0: print(f'{i}/{len(cat)} | errores: {len(errors)}')
    for name,rows,cols in [('videos',videos,['video_id','status']),('trayectorias',tracks,['video_id','track_id','decision']),('posibles_uniones',links,['video_id','track_from','track_to','gap_samples','decision']),('errores',errors,['video_id','error'])]:
        pd.DataFrame(rows) if rows else None
        df=pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols); df.to_csv(out/(name+'.csv'),index=False)
    # Name-based duplicate candidates only; not proof of same recording.
    dup=cat[['video_id','label','category','posture']].copy(); dup['possible_group']=dup.video_id.map(lambda x:Path(x).stem.lower()).str.replace(r'(?i)(?:_resized|_anonymized|\s*-\s*copy)+','',regex=True)
    dup[dup.possible_group.duplicated(False)].to_csv(out/'posibles_duplicados.csv',index=False)
    summary=dict(expected=len(cat),processed=len(videos),errors=len(errors),tracks=len(tracks),candidates=sum(t['decision']=='candidate' for t in tracks),review_tracks=sum(t['decision']=='review' for t in tracks),interpolated=sum(t['interpolated'] for t in tracks),possible_links=len(links),statuses=pd.Series([v['status'] for v in videos],dtype='object').value_counts().to_dict(),config=dict(conf=args.conf,max_gap=args.max_gap,max_span=args.max_span))
    (out/'resumen.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); print(summary); print(out); return int(bool(errors))

if __name__=='__main__': raise SystemExit(main())
