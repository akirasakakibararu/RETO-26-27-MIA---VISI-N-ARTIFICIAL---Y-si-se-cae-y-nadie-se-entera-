"""FallVision V3: benchmark estratificado y control de calidad no destructivo."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
import sys
import random
import statistics
import platform
import importlib.metadata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets' / 'fallvision'
CATALOG = BASE / 'metadata' / 'videos_catalogo.csv'
WEIGHTS = ROOT / 'yolo26s-pose.pt'
NAMES = ('nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder '
         'left_elbow right_elbow left_wrist right_wrist left_hip right_hip '
         'left_knee right_knee left_ankle right_ankle').split()
FIELDS = ['video_id', 'label', 'category', 'posture', 'frame', 'timestamp_s',
          'track_id', 'detected', 'bbox_conf', 'bbox_x1', 'bbox_y1', 'bbox_x2',
          'bbox_y2', 'frame_width', 'frame_height'] + [f'{n}_{s}' for n in NAMES
          for s in ('x', 'y', 'conf', 'x_norm', 'y_norm')]


INITIAL_IDS = ('fall/bed/f_raw_b_2/f_raw_b_2/B_N_540.mp4', 'fall/bed/f_raw_b_3/f_raw_b_3/B_N_01.mp4', 'fall/chair/f_raw_c_1/f_raw_c_1/C_M_01_resized.mp4', 'fall/chair/f_raw_c_2/f_raw_c_2/C_N_99_resized.mp4', 'fall/standing/f_raw_s_2/f_raw_s_2/S_M_01_resized.mp4', 'fall/standing/f_raw_s_3/f_raw_s_3/S_N_99_resized.mp4', 'no_fall/bed/nf_raw_b_1/nf_raw_b_1/B_N_540.mp4', 'no_fall/bed/nf_raw_b_2/nf_raw_b_2/B_N_01.mp4', 'no_fall/chair/nf_raw_c_2/nf_raw_c_2/C_M_01_resized.mp4', 'no_fall/chair/nf_raw_c_3/nf_raw_c_3/C_N_99_resized.mp4', 'no_fall/standing/nf_raw_s_2/nf_raw_s_2/S_M_01_resized.mp4', 'no_fall/standing/nf_raw_s_3/nf_raw_s_3/S_N_99_resized.mp4')
GROUPS = [(c,p) for c in ('fall','no_fall') for p in ('bed','chair','standing')]
EXPERIMENTS = [(3,640,.15,15),(7,640,.15,30),(8,960,.15,30)]


def select_sample(valid, seed, per_group):
    rng = random.Random(seed)
    selected = []
    for category, posture in GROUPS:
        pool = sorted((r for r in valid if (r['category'],r['posture']) == (category,posture)
                       and r['video_id'] not in INITIAL_IDS), key=lambda r:r['video_id'])
        if len(pool) < per_group:
            raise ValueError(f'Muestra insuficiente: {category}/{posture}')
        selected.extend(rng.sample(pool, per_group))
    return selected


def write_csv(path, rows, fields=None):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def pose_quality(points):
    # Heurísticas de visibilidad y simetría 2D; no equivalen a precisión anatómica.
    valid = [bool(math.isfinite(float(x)) and math.isfinite(float(y)) and
             math.isfinite(float(c)) and c >= .3 and not (x == 0 and y == 0))
             for x,y,c in points]
    visible = sum(valid)
    torso = sum(valid[i] for i in (5,6,11,12))
    ratios = []
    for a,b,c,d in ((5,7,6,8),(7,9,8,10),(11,13,12,14),(13,15,14,16)):
        if all(valid[i] for i in (a,b,c,d)):
            l = math.hypot(*(float(points[a][j])-float(points[b][j]) for j in (0,1)))
            r = math.hypot(*(float(points[c][j])-float(points[d][j]) for j in (0,1)))
            if min(l,r) > 1e-6:
                ratios.append(max(l,r)/min(l,r))
    return visible, torso, len(ratios), sum(x > 3 for x in ratios)


def json_default(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def process(row, model, cv2, out, args, config):
    source = ROOT / row['path']
    # Each source retains its original identity, even with repeated basenames.
    dest = (out / Path(row['video_id'])).with_suffix('.csv')
    annotated = (out.parent / 'annotated' / Path(row['video_id'])).with_suffix('.mp4')
    meta = dest.with_suffix('.json')
    timing = dest.with_suffix('.timing.csv')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    stat = source.stat()
    signature = dict(config, source_size=stat.st_size, source_mtime=stat.st_mtime_ns)
    if not args.rehacer and dest.is_file() and meta.is_file():
        try:
            old = json.loads(meta.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            old = {}
        if old.get('signature') == signature and old.get('status') == 'ok' and dest.stat().st_size == old.get('csv_bytes') and timing.is_file() and timing.stat().st_size == old.get('timing_bytes') and (not args.annotate or (annotated.is_file() and annotated.stat().st_size > 0)):
            return 'omitido', old
    fps = float(row['fps'])
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        raise ValueError(f'FPS anómalos ({fps}); revisar con ffprobe antes de procesar')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('No se pudo abrir el vídeo')
    tmp = dest.with_suffix('.csv.part')
    # Reset temporal tracking state between independent recordings.
    if model.predictor is not None:
        for tracker in getattr(model.predictor, 'trackers', []):
            tracker.reset()
    decoded = sampled = detected_frames = rows = 0
    next_t = 0.0
    interval = 1.0 / min(fps, args.fps)
    start = time.perf_counter()
    tracks = defaultdict(list)
    kp_total = kp_low = kp_zero = untracked = multi_frames = 0
    kp_sum = 0.0
    track_quality = defaultdict(list)
    timing_rows = []
    pts_all = []
    weak = asymmetric = checked = quality_frames = detections = 0
    quality_samples = set()
    weak_frames = set()
    video_writer = None
    video_tmp = annotated.with_suffix('.part.mp4')
    if args.annotate:
        annotated.parent.mkdir(parents=True, exist_ok=True)
    if args.device != 'cpu':
        import torch
        torch.cuda.synchronize(int(args.device))
        torch.cuda.reset_peak_memory_stats(int(args.device))
    try:
        with tmp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx = decoded
                decoded += 1
                t = idx / fps  # CFR proxy for reproducibility; observed decoder timestamps stored separately
                observed = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
                pts_all.append(observed if math.isfinite(observed) and observed >= 0 else None)
                if t + 1e-8 < next_t:
                    continue
                next_t += interval
                sampled += 1
                timing_rows.append(dict(frame=idx, sample=sampled-1, timestamp_s=round(t,6), decoder_timestamp_s=observed if math.isfinite(observed) and observed >= 0 else ''))
                h, w = frame.shape[:2]
                result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                                     device=args.device, imgsz=args.imgsz, conf=args.conf,
                                     quantize=16 if args.device != 'cpu' else 32, verbose=False)[0]
                if args.annotate:
                    if video_writer is None:
                        video_writer = cv2.VideoWriter(str(video_tmp), cv2.VideoWriter_fourcc(*'mp4v'), min(fps, args.fps), (w,h))
                        if not video_writer.isOpened():
                            raise RuntimeError('No se pudo crear el vídeo anotado')
                    plotted = result.plot()
                    cv2.putText(plotted, f'Frame {idx} | {t:.2f}s', (10,30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
                    video_writer.write(plotted)
                common = {k: row[k] for k in ('video_id', 'label', 'category', 'posture')}
                common.update(frame=idx, timestamp_s=round(t, 6), frame_width=w, frame_height=h)
                boxes, kp = result.boxes, result.keypoints
                if boxes is None or kp is None or len(boxes) == 0:
                    writer.writerow(dict(common, detected=0))
                    rows += 1
                    continue
                detected_frames += 1
                coords = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                pts = kp.data.cpu().numpy()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                if pts.shape[1:] != (17, 3) or len(pts) != len(boxes):
                    raise RuntimeError(f'Formato de keypoints inesperado: {pts.shape}')
                multi_frames += int(len(boxes) > 1)
                for i, (x1,y1,x2,y2) in enumerate(coords):
                    visible, torso, pairs, asym = pose_quality(pts[i])
                    is_weak = visible < 6 or torso < 2
                    detections += 1
                    weak += int(is_weak)
                    checked += int(pairs > 0)
                    asymmetric += int(asym > 0)
                    if is_weak: weak_frames.add(sampled-1)
                    else: quality_samples.add(sampled-1)
                    if ids[i] is not None:
                        track_quality[ids[i]].append((visible,torso,is_weak,pairs,asym,float(confs[i])))
                    if ids[i] is None:
                        untracked += 1
                    else:
                        tracks[ids[i]].append(sampled - 1)
                    record = dict(common, detected=1, track_id=ids[i], bbox_conf=float(confs[i]),
                                  bbox_x1=float(x1), bbox_y1=float(y1), bbox_x2=float(x2), bbox_y2=float(y2))
                    for n, (x,y,c) in zip(NAMES, pts[i]):
                        record[f'{n}_conf'] = float(c)
                        kp_total += 1
                        kp_sum += float(c)
                        kp_low += int(c < .3)
                        kp_zero += int(x == 0 and y == 0)
                        if c > 0 and math.isfinite(x) and math.isfinite(y):
                            record.update({f'{n}_x':float(x), f'{n}_y':float(y),
                                           f'{n}_x_norm':float(x/w), f'{n}_y_norm':float(y/h)})
                    writer.writerow(record)
                    rows += 1
        if video_writer is not None:
            video_writer.release()
            video_writer = None
            os.replace(video_tmp, annotated)
        if not decoded:
            raise RuntimeError('No se decodificó ningún frame')
        expected = int(float(row['frames']))
        warnings = []
        if abs(decoded - expected) > max(2, expected * 0.05):
            warnings.append(f'Frames decodificados {decoded} != catálogo {expected}')
        if not detected_frames:
            warnings.append('Ninguna persona detectada')
        if args.device != 'cpu':
            torch.cuda.synchronize(int(args.device))
            peak = torch.cuda.max_memory_reserved(int(args.device)) / 1024**2
        else:
            peak = None
        track_stats = [dict(track_id=k, observations=len(v), first_sample=v[0], last_sample=v[-1], gaps=sum(b-a-1 for a,b in zip(v,v[1:]))) for k,v in sorted(tracks.items())]
        valid_pts = all(x is not None for x in pts_all) and len(pts_all) > 1
        monotonic = valid_pts and all(b > a for a,b in zip(pts_all,pts_all[1:]))
        pts_span = pts_all[-1]-pts_all[0] if monotonic else None
        max_drift = max(abs((x-pts_all[0])-i/fps) for i,x in enumerate(pts_all)) if monotonic else None
        if not monotonic:
            warnings.append('Timestamps del decodificador no verificables o no crecientes; se conserva aproximación CFR')
        elif max_drift > max(.05,2/fps):
            warnings.append('Desviación temporal respecto al modelo CFR; revisar timestamps antes de calcular velocidades')
        for ts in track_stats:
            q = track_quality[ts['track_id']]
            ts.update(coverage_video=ts['observations']/sampled,
                      mean_visible_kp=sum(x[0] for x in q)/len(q),
                      mean_visible_torso=sum(x[1] for x in q)/len(q),
                      weak_fraction=sum(x[2] for x in q)/len(q),
                      symmetry_checked=sum(x[3]>0 for x in q),
                      asymmetry_flags=sum(x[4]>0 for x in q),
                      mean_bbox_conf=sum(x[5] for x in q)/len(q),
                      review_candidate=(sum(x[2] for x in q)/len(q) >= .5 or len(q) <= 2))
        if len(quality_samples)/sampled < .8:
            warnings.append('Cobertura de poses con visibilidad mínima inferior al 80%; revisar protagonista')
        if any(t['review_candidate'] for t in track_stats):
            warnings.append('Trayectorias cortas o de baja visibilidad; revisar posibles falsos positivos u oclusiones')
        if detected_frames / sampled < .8:
            warnings.append('Cobertura inferior al 80%; revisar visualmente')
        write_csv(timing, timing_rows)
        summary = dict(timing_bytes=timing.stat().st_size, timestamp_basis='frame_index/catalog_fps',
                       decoder_timestamps_monotonic=bool(monotonic), decoder_span_s=pts_span,
                       max_cfr_drift_s=max_drift, detections=detections,
                       weak_pose_count=weak, weak_pose_fraction=weak/detections if detections else None,
                       visible_pose_frames=len(quality_samples), visible_pose_coverage=len(quality_samples)/sampled,
                       weak_pose_frames=len(weak_frames), symmetry_checked_poses=checked,
                       asymmetry_flags=asymmetric,
                       review_tracks=sum(t['review_candidate'] for t in track_stats),
                       coverage=detected_frames/sampled, multi_frames=multi_frames, untracked=untracked,
                       keypoints=kp_total, mean_kp_conf=kp_sum/kp_total if kp_total else None,
                       low_kp=kp_low, zero_kp=kp_zero, tracks=track_stats, peak_reserved_mib=peak,
                       video_id=row['video_id'], status='ok', signature=signature,
                       decoded=decoded, sampled=sampled, detected_frames=detected_frames,
                       rows=rows, seconds=round(time.perf_counter()-start, 3), warnings=warnings,
                       csv_bytes=tmp.stat().st_size)
        os.replace(tmp, dest)
        atomic_json(meta, summary)
        return 'procesado', summary
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prueba', action='store_true', help='1 vídeo nuevo por categoría y postura')
    modes.add_argument('--todo', action='store_true')
    modes.add_argument('--benchmark', action='store_true')
    modes.add_argument('--listar-muestra', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--por-categoria', type=int, default=20)
    parser.add_argument('--sin-anotados', action='store_true', help='No guardar MP4 en benchmark')
    modes.add_argument('--listar', action='store_true')
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.15)
    parser.add_argument('--device', default='0')
    parser.add_argument('--annotate', action='store_true', help='Guardar vídeos anotados (solo prueba/benchmark)')
    parser.add_argument('--rehacer', action='store_true')
    args = parser.parse_args()
    if not 0 < args.fps <= 120 or not 0 < args.conf <= 1:
        parser.error('FPS o confianza fuera de rango')
    with CATALOG.open(encoding='utf-8-sig', newline='') as f:
        catalog = list(csv.DictReader(f))
    valid = [r for r in catalog if r['status'] == 'ok' and 1 <= float(r['fps']) <= 120]
    excluded = [r for r in catalog if r not in valid]
    print(f'Catálogo: {len(catalog)} | Elegibles: {len(valid)} | Revisar: {len(excluded)}')
    for r in excluded:
        print('REVISAR:', r['video_id'], 'FPS:', r['fps'])
    if args.listar:
        return
    if args.por_categoria < 1:
        parser.error('--por-categoria debe ser positivo')
    benchmark_root = BASE / 'benchmarks_v3' / f'seed{args.seed}_n{args.por_categoria}'
    if args.benchmark or args.listar_muestra or args.prueba:
        valid = select_sample(valid,args.seed,args.por_categoria)
        if args.prueba:
            valid = [r for i,r in enumerate(valid) if i % args.por_categoria == 0]
        else:
            benchmark_root.mkdir(parents=True,exist_ok=True)
            manifest = benchmark_root / 'muestra.csv'
            if manifest.exists():
                with manifest.open(encoding='utf-8-sig',newline='') as f:
                    old = list(csv.DictReader(f))
                if old != valid:
                    raise RuntimeError('La muestra existente no coincide con el catálogo actual. Usa otra semilla o revisa el catálogo.')
            else:
                write_csv(manifest,valid)
            print('Muestra:',manifest)
        for g in GROUPS:
            print(*g, sum((r['category'],r['posture']) == g for r in valid))
        if args.listar_muestra:
            return
    if args.todo and args.annotate:
        parser.error("Usa --annotate solo con --prueba o --benchmark")
    if os.environ.get('KMP_DUPLICATE_LIB_OK', '').upper() in ('TRUE','1'):
        raise RuntimeError('Desactiva KMP_DUPLICATE_LIB_OK antes de procesar')
    import torch
    import cv2
    import ultralytics
    from ultralytics import YOLO
    from tqdm import tqdm
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible en este entorno')
    if args.device != 'cpu' and not args.device.isdigit():
        parser.error('device debe ser cpu o un índice CUDA, por ejemplo 0')
    if os.environ.get('KMP_DUPLICATE_LIB_OK', '').upper() in ('TRUE','1'):
        raise RuntimeError('Desactiva KMP_DUPLICATE_LIB_OK antes de procesar')
    if args.benchmark:
        args.annotate = not args.sin_anotados
        combinations = EXPERIMENTS
    else:
        combinations = [(0,args.imgsz,args.conf,args.fps)]
    model_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    comparison = []
    if args.benchmark:
        atomic_json(benchmark_root / 'entorno.json', dict(python=sys.version, platform=platform.platform(), packages={d.metadata.get('Name','unknown'):d.version for d in importlib.metadata.distributions()}, model_sha256=model_hash, seed=args.seed, por_categoria=args.por_categoria))
    failed = False
    for number,args.imgsz,args.conf,args.fps in combinations:
        config = dict(model_sha256=model_hash, ultralytics=ultralytics.__version__,
                      torch=torch.__version__, opencv=cv2.__version__, fps=args.fps,
                      imgsz=args.imgsz, conf=args.conf, device=args.device, schema=3,
                      quantize=16 if args.device != 'cpu' else 32, annotate=args.annotate)
        name = f'{args.imgsz}_conf{args.conf:g}_fps{args.fps:g}'
        if args.benchmark:
            name = f'EXP{number:02d}_{name}'
        folder = (benchmark_root if args.benchmark else BASE / ('pose_v3_prueba' if args.prueba else 'pose_v3')) / name
        out = folder / 'keypoints'
        out.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(WEIGHTS))
        counts = {'procesado':0,'omitido':0,'error':0}
        errors, summaries = [], []
        for r in tqdm(valid, desc=name, unit='video'):
            try:
                status, summary = process(r, model, cv2, out, args, config)
                counts[status] += 1
                summaries.append(summary)
                if summary['warnings']:
                    tqdm.write(f"REVISAR {r['video_id']}: {summary['warnings']}")
            except Exception as e:
                counts['error'] += 1
                errors.append(dict(video_id=r['video_id'], error=str(e)))
                tqdm.write(f"ERROR {r['video_id']}: {e}")
                model.predictor = None
        report = folder / ('metrics.json' if args.benchmark or args.todo else 'metrics_prueba.json')
        atomic_json(report, dict(config=config, counts=counts, excluded=excluded, errors=errors, videos=summaries))
        video_rows = []
        track_rows = []
        for v in summaries:
            video_rows.append({k: val for k,val in v.items() if k not in ('tracks','signature','warnings')} | {'warnings': ' | '.join(v['warnings']), 'category':v['video_id'].split('/')[0], 'posture':v['video_id'].split('/')[1]})
            for track in v['tracks']:
                track_rows.append({'video_id':v['video_id'], **track})
        if video_rows: write_csv(folder / 'calidad_videos.csv',video_rows)
        if track_rows: write_csv(folder / 'calidad_tracks.csv',track_rows)
        frames = sum(s['sampled'] for s in summaries)
        detected = sum(s['detected_frames'] for s in summaries)
        points = sum(s['keypoints'] for s in summaries)
        secs = sum(s['seconds'] for s in summaries)
        comparison.append(dict(experiment=name, imgsz=args.imgsz, conf=args.conf, fps=args.fps,
            videos=len(summaries), errors=counts['error'], frames=frames, detected=detected,
            coverage=detected/frames if frames else None,
            mean_kp_conf=sum((s['mean_kp_conf'] or 0)*s['keypoints'] for s in summaries)/points if points else None,
            low_kp_fraction=sum(s['low_kp'] for s in summaries)/points if points else None,
            multi_frames=sum(s['multi_frames'] for s in summaries),
            untracked=sum(s['untracked'] for s in summaries),
            track_gaps=sum(t['gaps'] for s in summaries for t in s['tracks']),
            processing_fps=frames/secs if secs else None,
            peak_reserved_mib=max((s['peak_reserved_mib'] or 0 for s in summaries),default=0),
            seconds=secs,
            visible_pose_coverage=sum(s['visible_pose_frames'] for s in summaries)/frames if frames else None,
            weak_pose_fraction=sum(s['weak_pose_count'] for s in summaries)/max(1,sum(s['detections'] for s in summaries)) if any(s['detections'] for s in summaries) else None,
            review_tracks=sum(s['review_tracks'] for s in summaries),
            timestamp_review=sum(any('timestamp' in w.lower() or 'temporal' in w.lower() for w in s['warnings']) for s in summaries)))
        print(counts, 'Frames:', frames, 'Detectados:', detected, 'Informe:', report)
        failed |= bool(errors)
        del model
        if args.device != 'cpu':
            torch.cuda.empty_cache()
    if args.benchmark:
        path = benchmark_root / 'comparativa.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        print('Comparativa:', path)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
