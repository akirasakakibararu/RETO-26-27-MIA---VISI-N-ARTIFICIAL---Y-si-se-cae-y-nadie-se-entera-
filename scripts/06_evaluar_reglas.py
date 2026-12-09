"""Aplica las reglas de caída (reglas_caida.py) a los CSV de keypoints y mide aciertos.

Norma 4: los vídeos de test no se usan para ajustar las reglas. Ajustad las
constantes solo con train/validación y pasad test una única vez al final.

Los clips de FallVision duran 2-5 s, así que nunca llegan a T_SUELO_AVISO (30 s).
Por eso se mide la detección (entra en DUDA o CAIDA). Para simular el aviso en
clips cortos: --t-aviso 1.5

Ejemplos:
    python scripts/06_evaluar_reglas.py
    python scripts/06_evaluar_reglas.py --detalle
    python scripts/06_evaluar_reglas.py --t-aviso 1.5
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglas_caida as rc  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
POR_DEFECTO = ROOT / 'datasets' / 'fallvision' / 'pose_v2' / '640_conf0.25_fps15' / 'keypoints'
NOMBRES = ('nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder '
           'left_elbow right_elbow left_wrist right_wrist left_hip right_hip '
           'left_knee right_knee left_ankle right_ankle').split()
assert NOMBRES[rc.CADERA_IZQ] == 'left_hip', 'Orden de keypoints incorrecto (norma 3)'


def detecciones_por_fotograma(df):
    """Agrupa las filas del CSV en [(t, ancho, alto, [(caja, puntos, conf), ...])]."""
    salida = []
    for frame, g in df.groupby('frame', sort=True):
        fila = g.iloc[0]
        dets = []
        for _, r in g[g['detected'] == 1].iterrows():
            puntos = np.zeros((17, 3))
            for i, n in enumerate(NOMBRES):
                x, y, c = r.get(f'{n}_x'), r.get(f'{n}_y'), r.get(f'{n}_conf')
                if pd.notna(x) and pd.notna(y) and pd.notna(c):
                    puntos[i] = (x, y, c)
            dets.append(((r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2), puntos, r.bbox_conf))
        salida.append((float(fila.timestamp_s), float(fila.frame_width), float(fila.frame_height), dets))
    return salida


def evaluar_video(ruta, t_aviso, detalle):
    df = pd.read_csv(ruta)
    detector = rc.DetectorCaidas(t_suelo_aviso=t_aviso)
    estados, eventos, motivo_duda, suelo_final = Counter(), [], '', 0
    for t, ancho, alto, dets in detecciones_por_fotograma(df):
        persona = rc.elegir_persona(dets)
        if persona is None:
            d = detector.actualizar(t)
        else:
            caja, puntos, _ = persona
            d = detector.actualizar(t, puntos, caja, ancho, alto)
        estados[d.estado] += 1
        if d.postura != 'sin_persona':
            suelo_final = int(d.en_suelo)
        if d.estado != rc.NORMAL and not motivo_duda:
            motivo_duda = f'{t:.1f}s {d.motivo}'
        if d.evento:
            eventos.append(f'{t:.1f}s {d.evento}')
        if detalle:
            ang = f'{d.medidas.angulo:5.1f}' if d.medidas and d.medidas.angulo is not None else '    -'
            alt = f'{d.alto_rel:4.2f}' if d.alto_rel is not None else '   -'
            print(f'    t={t:5.2f} {d.estado:6} {d.postura:11} ang={ang} alto={alt} '
                  f'v={d.velocidad:5.2f} seg={d.segundos:4.1f} | {d.motivo}')
    fila = df.iloc[0]
    return dict(video_id=fila.video_id, real=int(fila.label), postura_inicial=fila.posture,
                detectada=int(estados[rc.DUDA] + estados[rc.CAIDA] > 0), aviso=int(estados[rc.CAIDA] > 0),
                suelo_final=suelo_final,
                fotogramas=sum(estados.values()), duda=estados[rc.DUDA], caida=estados[rc.CAIDA],
                primer_motivo=motivo_duda, eventos='; '.join(eventos))


def resumen(filas, columna):
    vp = sum(f['real'] == 1 and f[columna] == 1 for f in filas)
    fn = sum(f['real'] == 1 and f[columna] == 0 for f in filas)
    fp = sum(f['real'] == 0 and f[columna] == 1 for f in filas)
    vn = sum(f['real'] == 0 and f[columna] == 0 for f in filas)
    sens = vp / (vp + fn) if vp + fn else float('nan')
    espe = vn / (vn + fp) if vn + fp else float('nan')
    prec = vp / (vp + fp) if vp + fp else float('nan')
    print(f'  VP={vp} FN={fn} FP={fp} VN={vn} | sensibilidad={sens:.2f} '
          f'especificidad={espe:.2f} precisión={prec:.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keypoints', type=Path, default=POR_DEFECTO, help='carpeta con los CSV de keypoints')
    p.add_argument('--t-aviso', type=float, default=rc.T_SUELO_AVISO, help='segundos antes de avisar (solo para experimentar)')
    p.add_argument('--detalle', action='store_true', help='muestra la decisión fotograma a fotograma')
    p.add_argument('--salida', type=Path, default=ROOT / 'resultados' / 'reglas_fallvision.csv')
    args = p.parse_args()

    rutas = sorted(args.keypoints.rglob('*.csv'))
    if not rutas:
        sys.exit(f'No hay CSV en {args.keypoints}')
    filas = []
    for ruta in rutas:
        if args.detalle:
            print(f'\n{ruta.relative_to(args.keypoints)}')
        f = evaluar_video(ruta, args.t_aviso, args.detalle)
        filas.append(f)
        ok = 'OK  ' if f['detectada'] == f['real'] else 'FALLO'
        print(f"{ok} real={'caída' if f['real'] else 'normal':6} detectada={f['detectada']} aviso={f['aviso']} "
              f"{f['video_id']} | {f['primer_motivo'] or '-'}")

    print(f'\n{len(filas)} vídeos. Detección (entra en DUDA o CAIDA):')
    resumen(filas, 'detectada')
    print('Termina en el suelo (fuera de cama/sofá) al acabar el clip:')
    resumen(filas, 'suelo_final')
    print(f'Aviso (CAIDA tras {args.t_aviso:g} s):')
    resumen(filas, 'aviso')
    por_postura = defaultdict(list)
    for f in filas:
        por_postura[f['postura_inicial']].append(f)
    for postura, fs in sorted(por_postura.items()):
        aciertos = sum(f['detectada'] == f['real'] for f in fs)
        print(f'  {postura:9} {aciertos}/{len(fs)} aciertos')

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f'\nResultados en {args.salida.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
