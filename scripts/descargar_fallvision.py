import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://dataverse.harvard.edu'
DOI = 'doi:10.7910/DVN/75QPKK'
ROOT = Path(__file__).resolve().parent.parent / 'datasets' / 'fallvision'
IDS = {10857218, *range(10857222, 10857241)}
s = requests.Session()
s.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2, status_forcelist=[429,500,502,503,504])))

def inventory():
    r = s.get(BASE+'/api/datasets/:persistentId/', params={'persistentId': DOI}, timeout=60)
    r.raise_for_status()
    version = r.json()['data']['latestVersion']
    files = []
    for f in version['files']:
        d = f['dataFile']
        files.append(dict(id=d['id'], name=d['filename'], directory=f.get('directoryLabel',''), size=d.get('filesize'), checksum=d.get('checksum'), restricted=f.get('restricted',False), original_id=d['id'] in IDS))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'inventario.json').write_text(json.dumps({'version':version.get('versionNumber'), 'files':files}, indent=2, ensure_ascii=False), encoding='utf-8')
    return files

def verify(p,f):
    if f['size'] is not None and p.stat().st_size != f['size']: return False
    c=f['checksum']
    if c:
        h=hashlib.new(c['type'].lower().replace('-',''))
        with p.open('rb') as stream:
            for b in iter(lambda:stream.read(1024*1024),b''): h.update(b)
        return h.hexdigest().lower()==c['value'].lower()
    return True

def download(f):
    dest=ROOT/'archives'/str(f['id'])/Path(f['name']).name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and verify(dest,f): return dest
    part=dest.with_name(dest.name+'.part')
    offset=part.stat().st_size if part.exists() else 0
    if f['size'] is not None and offset>=f['size']:
        if verify(part,f): part.replace(dest); return dest
        part.unlink(); offset=0
    with s.get(f"{BASE}/api/access/datafile/{f['id']}",headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(30,120)) as r:
        r.raise_for_status()
        if 'text/html' in r.headers.get('Content-Type','').lower(): raise RuntimeError('Respuesta HTML inesperada')
        append=offset>0 and r.status_code==206
        if r.status_code==206 and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'): raise RuntimeError('Rango incorrecto')
        with part.open('ab' if append else 'wb') as out:
            for chunk in r.iter_content(1024*1024):
                if chunk: out.write(chunk)
    if not verify(part,f): raise RuntimeError(f'Integridad incorrecta: {part}')
    part.replace(dest)
    return dest

def extract(p,f,seven):
    out=ROOT/'raw'/str(f['id'])
    out.mkdir(parents=True,exist_ok=True)
    if p.suffix.lower()=='.csv': shutil.copy2(p,out/p.name)
    else:
        subprocess.run([seven,'x',str(p),'-o'+str(out),'-y','-r','*.csv'],check=True)
    csvs=list(out.rglob('*.csv'))
    if not csvs: raise RuntimeError('No se encontraron CSV')
    print(f'  {len(csvs)} CSV en {out}')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--download',action='store_true')
    ap.add_argument('--ids',nargs='+',type=int)
    ap.add_argument('--sevenzip',default=r'C:\Program Files\7-Zip\7z.exe')
    args=ap.parse_args()
    files=inventory()
    candidates=[f for f in files if f['original_id'] or f['name'].lower().endswith('.csv')]
    for f in candidates:
        print(f"{f['id']} | {f['directory']}/{f['name']} | {(f['size'] or 0)/1024**2:.2f} MiB | restringido={f['restricted']}")
    print(f'Inventario: {ROOT / "inventario.json"}')
    if not args.download: return
    if not args.ids: ap.error('Indica los IDs verificados mediante --ids')
    selected=[f for f in files if f['id'] in args.ids]
    if set(args.ids)!={f['id'] for f in selected}: ap.error('ID ausente del inventario')
    if any(f['restricted'] or Path(f['name']).suffix.lower() not in {'.rar','.zip','.csv'} for f in selected): ap.error('Archivo restringido o formato no admitido')
    if any(not f['name'].lower().endswith('.csv') for f in selected) and not (Path(args.sevenzip).is_file() or shutil.which(args.sevenzip)): ap.error('Instala 7-Zip o indica --sevenzip')
    failed=[]
    for f in selected:
        try:
            print('Procesando',f['name'])
            extract(download(f),f,args.sevenzip)
        except Exception as e:
            failed.append(f['id']); print('ERROR:',e)
    if failed: raise SystemExit(f'Archivos pendientes: {failed}')

if __name__=='__main__': main()
