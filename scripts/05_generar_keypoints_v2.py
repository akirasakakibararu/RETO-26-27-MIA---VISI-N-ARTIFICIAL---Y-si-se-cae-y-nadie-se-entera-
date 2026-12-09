"""FallVision: extracción reanudable de pose por vídeo (YOLO26 + ByteTrack)."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
import sys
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


def atomic_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def process(row, model, cv2, out, args, config):
    source = ROOT / row['path']
    # Each source retains its original identity, even with repeated basenames.
    dest = (out / Path(row['video_id'])).with_suffix('.csv')
    annotated = (out.parent / 'annotated' / Path(row['video_id'])).with_suffix('.mp4')
    meta = dest.with_suffix('.json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    stat = source.stat()
    signature = dict(config, source_size=stat.st_size, source_mtime=stat.st_mtime_ns)
    if not args.rehacer and dest.is_file() and meta.is_file():
        old = json.loads(meta.read_text(encoding='utf-8'))
        if old.get('signature') == signature and old.get('status') == 'ok' and dest.stat().st_size == old.get('csv_bytes') and (not args.annotate or (annotated.is_file() and annotated.stat().st_size > 0)):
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
                t = idx / fps  # approximate CFR timestamps; not container PTS
                if t + 1e-8 < next_t:
                    continue
                next_t += interval
                sampled += 1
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
        if detected_frames / sampled < .8:
            warnings.append('Cobertura inferior al 80%; revisar visualmente')
        summary = dict(coverage=detected_frames/sampled, multi_frames=multi_frames, untracked=untracked,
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
    modes.add_argument('--prueba', action='store_true', help='2 vídeos por categoría y postura')
    modes.add_argument('--todo', action='store_true')
    modes.add_argument('--benchmark', action='store_true')
    modes.add_argument('--listar', action='store_true')
    parser.add_argument('--fps', type=float, default=15)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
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
    if args.prueba or args.benchmark:
        from collections import defaultdict
        groups = defaultdict(list)
        for r in valid:
            groups[(r['category'],r['posture'])].append(r)
        valid = [r for group in groups.values() for r in (group[0], group[-1])]
    if args.todo and args.annotate:
        parser.error("Usa --annotate solo con --prueba o --benchmark")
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
        args.annotate = True
        combinations = [(640,.25,15),(960,.25,15),(640,.15,15),(960,.15,15),
                        (640,.25,30),(960,.25,30),(640,.15,30),(960,.15,30)]
    else:
        combinations = [(args.imgsz,args.conf,args.fps)]
    model_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    comparison = []
    failed = False
    for number,(args.imgsz,args.conf,args.fps) in enumerate(combinations,1):
        config = dict(model_sha256=model_hash, ultralytics=ultralytics.__version__,
                      torch=torch.__version__, opencv=cv2.__version__, fps=args.fps,
                      imgsz=args.imgsz, conf=args.conf, device=args.device, schema=2,
                      quantize=16 if args.device != 'cpu' else 32, annotate=args.annotate)
        name = f'{args.imgsz}_conf{args.conf:g}_fps{args.fps:g}'
        if args.benchmark:
            name = f'EXP{number:02d}_{name}'
        folder = BASE / ('benchmarks' if args.benchmark else 'pose_v2') / name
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
            seconds=secs))
        print(counts, 'Frames:', frames, 'Detectados:', detected, 'Informe:', report)
        failed |= bool(errors)
        del model
        if args.device != 'cpu':
            torch.cuda.empty_cache()
    if args.benchmark:
        path = BASE / 'benchmarks' / 'comparativa.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        print('Comparativa:', path)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
