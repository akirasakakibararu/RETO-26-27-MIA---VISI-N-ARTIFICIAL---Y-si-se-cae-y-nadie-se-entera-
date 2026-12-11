"""Catálogo de los vídeos sintéticos de la clase (videos/sinteticos/caida y videos/sinteticos/nocaida).

Crea o actualiza videos/sinteticos/catalogo.csv con una fila por vídeo.
- Columnas automáticas (se recalculan siempre): duración, fps, resolución, md5, duplicados.
- Columnas manuales (se conservan entre ejecuciones): grupo, usar, parte, t_caida, t_suelo,
  se_levanta, esperado, persona, habitacion, luz, herramienta, prompt, notas, nombre_original.

La etiqueta sale de la carpeta (caida / nocaida). Si un vídeo está mal clasificado,
se corrige con usar=no y una nota, o moviéndolo de carpeta.

Uso:
    python scripts/08_catalogo_sinteticos.py
"""
import csv
import hashlib
import sys
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / 'videos' / 'sinteticos'
CATALOGO = VIDEOS / 'catalogo.csv'
CARPETAS = {'caida': 'caida', 'nocaida': 'no_caida'}
EXTENSIONES = {'.mp4', '.mov', '.avi', '.mkv'}

AUTOMATICAS = ['video_id', 'etiqueta', 'duracion_s', 'fps', 'frames', 'ancho', 'alto', 'md5', 'duplicado_de']
MANUALES = ['grupo', 'usar', 'parte', 'esperado', 't_caida', 't_suelo', 'se_levanta',
            'persona', 'habitacion', 'luz', 'herramienta', 'prompt', 'notas',
            'nombre_original']   # nombre con el que llegó de la clase, antes de limpiar el nombre
# esperado: qué debe hacer el sistema con el vídeo completo
#   aviso    = caída sin levantarse  → debe llegar a CAIDA (aviso)
#   registro = caída y se levanta     → DUDA y vuelta a NORMAL, sin aviso
#   nada     = no caída               → no debe avisar (una DUDA breve se tolera)


def md5(ruta):
    h = hashlib.md5()
    with ruta.open('rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def main():
    anteriores = {}
    if CATALOGO.is_file():
        with CATALOGO.open(encoding='utf-8-sig', newline='') as f:
            anteriores = {r['video_id']: r for r in csv.DictReader(f)}

    filas, vistos = [], {}
    for carpeta, etiqueta in CARPETAS.items():
        for ruta in sorted((VIDEOS / carpeta).rglob('*')):
            if ruta.suffix.lower() not in EXTENSIONES:
                continue
            cap = cv2.VideoCapture(str(ruta))
            fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ancho, alto = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            vid = ruta.relative_to(VIDEOS).as_posix()
            huella = md5(ruta)
            fila = dict(video_id=vid, etiqueta=etiqueta, duracion_s=round(frames / fps, 2) if fps else '',
                        fps=round(fps, 2), frames=frames, ancho=ancho, alto=alto, md5=huella,
                        duplicado_de=vistos.get(huella, ''))
            vistos.setdefault(huella, vid)
            previa = anteriores.get(vid, {})
            for c in MANUALES:
                fila[c] = previa.get(c, '')
            if not fila['usar']:
                fila['usar'] = 'no' if fila['duplicado_de'] else 'si'
            if not fila['esperado']:
                fila['esperado'] = 'aviso' if etiqueta == 'caida' else 'nada'
            filas.append(fila)

    with CATALOGO.open('w', encoding='utf-8-sig', newline='') as f:   # utf-8-sig: se abre bien en Excel
        w = csv.DictWriter(f, fieldnames=AUTOMATICAS + MANUALES)
        w.writeheader()
        w.writerows(filas)

    desaparecidos = set(anteriores) - {f['video_id'] for f in filas}
    print(f'{len(filas)} vídeos → {CATALOGO.relative_to(ROOT)}')
    print(f"  caída: {sum(f['etiqueta'] == 'caida' for f in filas)} | no caída: {sum(f['etiqueta'] == 'no_caida' for f in filas)}"
          f" | usar=no: {sum(f['usar'] == 'no' for f in filas)}")
    for f in filas:
        if f['duplicado_de']:
            print(f"  DUPLICADO: {f['video_id']} = {f['duplicado_de']}")
    for v in sorted(desaparecidos):
        print(f'  YA NO EXISTE (se quita del catálogo): {v}')
    pendientes = sum(1 for f in filas if f['usar'] == 'si' and f['etiqueta'] == 'caida' and not f['t_suelo'])
    if pendientes:
        print(f'  Falta t_caida/t_suelo en {pendientes} vídeos de caída.')


if __name__ == '__main__':
    main()
