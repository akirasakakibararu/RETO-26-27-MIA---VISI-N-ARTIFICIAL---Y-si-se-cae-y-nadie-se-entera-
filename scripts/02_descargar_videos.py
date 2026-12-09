from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import sys
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets' / 'fallvision'
META = BASE / 'metadata' / 'dataverse_metadata.json'
URL = 'https://dataverse.harvard.edu/api/access/datafile/'


def catalog():
    data = json.loads(META.read_text(encoding='utf-8-sig'))
    files = data['data']['latestVersion']['files']
    rows = []
    for f in files:
        parts = f.get('directoryLabel', '').split('/')
        if len(parts) != 4 or parts[-1] != 'Raw Video':
            continue
        d = f['dataFile']
        label = {'Fall': 'fall', 'No Fall': 'no_fall'}[parts[1]]
        posture = {'Bed': 'bed', 'Chair': 'chair', 'Stand': 'standing'}[parts[2]]
        assert re.fullmatch(r'(?:f|nf)_raw_[bcs]_\d+\.rar', d['filename'])
        assert d['checksum']['type'] == 'MD5'
        rows.append(dict(id=d['id'], name=d['filename'], label=label,
                         posture=posture, size=d['filesize'],
                         md5=d['checksum']['value'], restricted=f['restricted']))
    return sorted(rows, key=lambda x: x['size'])


def md5(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def valid(path, row):
    return path.is_file() and path.stat().st_size == row['size'] and md5(path) == row['md5']


def download(row):
    folder = BASE / 'archives' / row['label'] / row['posture']
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / row['name']
    part = dest.with_suffix('.rar.part')
    if row['restricted']:
        raise RuntimeError('Archivo restringido; solicita acceso autorizado.')
    if valid(dest, row):
        print(f'Ya verificado: {dest.name}')
        return
    if dest.exists():
        raise RuntimeError(f'Archivo existente incorrecto: {dest}. Revísalo o muévelo.')
    offset = part.stat().st_size if part.exists() else 0
    if offset == row['size'] and valid(part, row):
        part.rename(dest)
        return
    if offset >= row['size']:
        raise RuntimeError(f'Parcial incorrecto: {part}. Revísalo o elimínalo antes de reintentar.')
    if shutil.disk_usage(folder).free < row['size'] - offset:
        raise RuntimeError('Espacio libre insuficiente.')
    headers = {'Accept-Encoding': 'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    with requests.get(URL + str(row['id']), headers=headers, stream=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        if 'text/html' in r.headers.get('Content-Type', '').lower():
            raise RuntimeError('El servidor devolvió HTML en lugar del archivo.')
        if r.status_code == 206:
            expected = f'bytes {offset}-{row["size"]-1}/{row["size"]}'
            if r.headers.get('Content-Range') != expected:
                raise RuntimeError('Content-Range inesperado; parcial conservado.')
        elif r.status_code == 200:
            if offset:
                print('El servidor no admite reanudación; reiniciando este archivo.')
            offset = 0
        else:
            raise RuntimeError(f'HTTP inesperado: {r.status_code}')
        with part.open('ab' if offset else 'wb') as f, tqdm(total=row['size'], initial=offset, unit='B', unit_scale=True, desc=row['name']) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    if not valid(part, row):
        raise RuntimeError(f'Tamaño o MD5 incorrecto: {part}')
    part.rename(dest)
    print(f'MD5 OK: {dest}')


def main():
    parser = argparse.ArgumentParser(description='Descarga selectiva FallVision RAW')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--listar', action='store_true')
    group.add_argument('--prueba', action='store_true')
    group.add_argument('--todo', action='store_true')
    group.add_argument('--id', type=int)
    args = parser.parse_args()
    rows = catalog()
    print(f'RAW: {len(rows)} archivos | {sum(r["size"] for r in rows)/1e9:.2f} GB')
    if args.listar:
        for r in rows:
            print(f'{r["id"]} | {r["label"]}/{r["posture"]} | {r["name"]} | {r["size"]/1e6:.2f} MB')
        return
    selected = rows[:1] if args.prueba else rows if args.todo else [r for r in rows if r['id'] == args.id]
    if not selected:
        parser.error('ID no encontrado entre los archivos RAW')
    for i, row in enumerate(selected, 1):
        print(f'[{i}/{len(selected)}] {row["name"]}')
        try:
            download(row)
        except (requests.RequestException, OSError, RuntimeError) as e:
            print(f'ERROR: {e}', file=sys.stderr)
            print('Descarga detenida; los parciales se conservan. URL:', URL + str(row['id']), file=sys.stderr)
            sys.exit(1)
    print('Descargas seleccionadas verificadas correctamente.')


if __name__ == '__main__':
    main()
