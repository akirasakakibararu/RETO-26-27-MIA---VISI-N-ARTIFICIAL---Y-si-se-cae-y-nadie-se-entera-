from pathlib import Path
import argparse
import csv
import shutil
import subprocess
import json
from collections import Counter
import cv2
from tqdm import tqdm
from importlib import import_module

# El script 02 debe estar en la misma carpeta.
download = import_module('02_descargar_videos')
BASE = download.BASE
EXT = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.mpg', '.mpeg', '.webm', '.mts', '.3gp'}


def find_7z(explicit):
    candidates = [explicit, shutil.which('7z'), r'C:\Program Files\7-Zip\7z.exe', r'C:\Program Files (x86)\7-Zip\7z.exe']
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise RuntimeError('No se encuentra 7-Zip. Instálalo o indica --seven-zip con la ruta a 7z.exe.')


def extract(row, exe):
    archive = BASE / 'archives' / row['label'] / row['posture'] / row['name']
    print(f'Verificando {archive.name}', flush=True)
    if not download.valid(archive, row):
        raise RuntimeError(f'RAR ausente o tamaño/MD5 incorrecto: {archive}')
    dest = BASE / 'raw' / row['label'] / row['posture'] / archive.stem
    marker = dest / '.extracted.json'
    expected = {'id': row['id'], 'md5': row['md5']}
    if marker.is_file() and json.loads(marker.read_text()) == expected:
        print(f'Extracción ya realizada: {dest.name}')
        return dest
    if dest.exists():
        raise RuntimeError(f'Carpeta sin marca válida: {dest}. Revísala antes de moverla o borrarla.')
    tmp = dest.with_name(dest.name + '.partial')
    if tmp.exists():
        raise RuntimeError(f'Extracción parcial encontrada: {tmp}. Revísala y elimínala antes de reintentar.')
    tmp.mkdir(parents=True)
    subprocess.run([exe, 'x', str(archive), f'-o{tmp}', '-y'], check=True)
    if not any(p.is_file() and p.suffix.lower() in EXT for p in tmp.rglob('*')):
        raise RuntimeError(f'No se encontraron vídeos reconocibles en {tmp}')
    (tmp / '.extracted.json').write_text(json.dumps(expected), encoding='utf-8')
    tmp.rename(dest)
    return dest


def inspect_video(path, row):
    cap = cv2.VideoCapture(str(path))
    try:
        opened = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) if opened else 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
        ok, _ = cap.read() if opened else (False, None)
        status = 'ok' if ok and fps > 0 and frames > 0 and width > 0 and height > 0 else 'review'
        return dict(video_id=path.relative_to(BASE / 'raw').as_posix(), path=path.relative_to(download.ROOT).as_posix(), archive=row['name'], archive_id=row['id'], label=int(row['label']=='fall'), category=row['label'], posture=row['posture'], fps=fps, frames=frames, width=width, height=height, duration_s=round(frames/fps, 3) if fps>0 else '', status=status)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prueba', action='store_true')
    mode.add_argument('--todo', action='store_true')
    parser.add_argument('--seven-zip')
    args = parser.parse_args()
    exe = find_7z(args.seven_zip)
    rows = download.catalog()
    if len(rows) != 20:
        raise RuntimeError(f'Se esperaban 20 RAR RAW; encontrados: {len(rows)}')
    selected = rows[:1] if args.prueba else rows
    records = []
    for row in selected:
        folder = extract(row, exe)
        videos = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
        for path in tqdm(videos, desc=f'Validando {row["name"]}'):
            records.append(inspect_video(path, row))
    out = BASE / 'metadata' / ('videos_prueba.csv' if args.prueba else 'videos_catalogo.csv')
    if not records:
        raise RuntimeError('No se encontraron vídeos.')
    with out.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('\nRESUMEN')
    for (category, posture), count in sorted(Counter((r['category'],r['posture']) for r in records).items()):
        print(f'{category:10} {posture:10} {count:5}')
    print(f'Total: {len(records)} | Revisar: {sum(r["status"] != "ok" for r in records)}')
    print(f'Duración total estimada: {sum(float(r["duration_s"] or 0) for r in records)/3600:.2f} h')
    if not args.prueba and len(records) != 5866:
        print('AVISO: el total no coincide con los 5866 vídeos descritos en el artículo; investigar antes de entrenar.')
    print(f'Catálogo: {out}')

if __name__ == '__main__':
    main()
