"""FallVision: extracción reanudable de pose por vídeo (YOLO26 + ByteTrack)."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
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
    meta = dest.with_suffix('.json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    stat = source.stat()
    signature = dict(config, source_size=stat.st_size, source_mtime=stat.st_mtime_ns)
    if not args.rehacer and dest.is_file() and meta.is_file():
        old = json.loads(meta.read_text(encoding='utf-8'))
        if old.get('signature') == signature and old.get('status') == 'ok' and dest.stat().st_size == old.get('csv_bytes'):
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
                                     half=args.device != 'cpu', verbose=False)[0]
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
                for i, (x1,y1,x2,y2) in enumerate(coords):
                    record = dict(common, detected=1, track_id=ids[i], bbox_conf=float(confs[i]),
                                  bbox_x1=float(x1), bbox_y1=float(y1), bbox_x2=float(x2), bbox_y2=float(y2))
                    for n, (x,y,c) in zip(NAMES, pts[i]):
                        record[f'{n}_conf'] = float(c)
                        if c > 0 and math.isfinite(x) and math.isfinite(y):
                            record.update({f'{n}_x':float(x), f'{n}_y':float(y),
                                           f'{n}_x_norm':float(x/w), f'{n}_y_norm':float(y/h)})
                    writer.writerow(record)
                    rows += 1
        if not decoded:
            raise RuntimeError('No se decodificó ningún frame')
        expected = int(float(row['frames']))
        warnings = []
        if abs(decoded - expected) > max(2, expected * 0.05):
            warnings.append(f'Frames decodificados {decoded} != catálogo {expected}')
        if not detected_frames:
            warnings.append('Ninguna persona detectada')
        summary = dict(video_id=row['video_id'], status='ok', signature=signature,
                       decoded=decoded, sampled=sampled, detected_frames=detected_frames,
                       rows=rows, seconds=round(time.perf_counter()-start, 3), warnings=warnings,
                       csv_bytes=tmp.stat().st_size)
        os.replace(tmp, dest)
        atomic_json(meta, summary)
        return 'procesado', summary
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prueba', action='store_true', help='2 vídeos por categoría y postura')
    modes.add_argument('--todo', action='store_true')
    modes.add_argument('--listar', action='store_true')
    parser.add_argument('--fps', type=float, default=15)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--device', default='0')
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
    if args.prueba:
        from collections import defaultdict
        groups = defaultdict(list)
        for r in valid:
            groups[(r['category'],r['posture'])].append(r)
        valid = [r for group in groups.values() for r in (group[0], group[-1])]
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from tqdm import tqdm
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible en este entorno')
    config = dict(model_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                  ultralytics=ultralytics.__version__, fps=args.fps, imgsz=args.imgsz,
                  conf=args.conf, device=args.device, schema=1)
    out = BASE / 'keypoints'
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    counts = {'procesado':0,'omitido':0,'error':0}
    errors = []
    summaries = []
    for r in tqdm(valid, desc='Vídeos', unit='video'):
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
            # Avoid carrying possibly inconsistent tracker state into the next video.
            model.predictor = None
    report = BASE / 'metadata' / ('keypoints_prueba.json' if args.prueba else 'keypoints_resumen.json')
    atomic_json(report, dict(counts=counts, excluded=excluded, errors=errors, videos=summaries))
    print(counts)
    print('Frames analizados:', sum(s['sampled'] for s in summaries))
    print('Frames con detección:', sum(s['detected_frames'] for s in summaries))
    print('Informe:', report)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
