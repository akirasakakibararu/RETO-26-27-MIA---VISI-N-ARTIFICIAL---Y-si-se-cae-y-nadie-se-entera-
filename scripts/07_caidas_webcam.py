"""Detección de caídas en directo con la webcam.

Fotograma → modelo de pose (17 puntos) → reglas_caida.py → NORMAL / DUDA / CAIDA → aviso.

Normas que cumple:
  1. Avisa a una persona (aviso simulado en consola y pantalla). Nunca llama al 112.
  2. No graba vídeo ni reconoce caras. Con la webcam no se guarda nada; solo se
     puede guardar el vídeo de salida cuando la entrada es un fichero (--video).
  3. Usa los 17 puntos en orden COCO (el 11 es la cadera izquierda).

Teclas:
  q / ESC  salir
  z        marcar zonas de cama/sofá: clic izquierdo añade puntos, clic derecho cierra la zona
  c        borrar todas las zonas
  s        guardar las zonas (config/zonas.json), se cargan solas al arrancar
  p        modo privacidad: solo el esqueleto sobre fondo negro
  r        "atendido": la persona de guardia confirma y el sistema vuelve a NORMAL
  m        cambiar entre modo una persona (recomendado) y modo varias personas

Modos:
  una     sigue solo a la persona más grande (la más cercana). Más robusto. Es el recomendado:
          el cliente vive solo/a. Si hay más gente, lo indica en pantalla.
  varias  aplica las reglas a cada persona por separado (seguimiento ByteTrack). Inconvenientes:
          si dos personas se cruzan o una queda tapada, el seguimiento puede confundirlas y dar
          falsas alarmas; una persona en la tele o un reflejo también puede contar como persona.

Ejemplos:
  python scripts/07_caidas_webcam.py
  python scripts/07_caidas_webcam.py --t-aviso 5            # para la demo, sin esperar 30 s
  python scripts/07_caidas_webcam.py --modelo runs/pose/train/weights/best.pt
  python scripts/07_caidas_webcam.py --modo varias
  python scripts/07_caidas_webcam.py --video videos/prueba.mp4 --guardar resultados/prueba_decision.mp4
"""
import argparse
import json
import os
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # evita el error OMP #15 en Windows/conda

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglas_caida as rc  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
ZONAS_JSON = ROOT / 'config' / 'zonas.json'
ANCHO_PANTALLA = 960  # se dibuja siempre a este ancho para que el texto se lea

# Pares de puntos COCO que forman el esqueleto
ESQUELETO = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
             (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
COLOR = {rc.NORMAL: (60, 180, 60), rc.DUDA: (0, 190, 255), rc.CAIDA: (40, 40, 230)}  # BGR
GRIS = (150, 150, 150)
GRAVEDAD = {rc.NORMAL: 0, rc.DUDA: 1, rc.CAIDA: 2}
T_AVISO_MODO = 6.0  # s que se muestra el aviso grande al pasar a modo varias
AVISO_VARIAS = ('Modo VARIAS PERSONAS: menos fiable que el de una persona.\n'
                '  - Si dos personas se cruzan o una queda tapada, el seguimiento puede confundirlas\n'
                '    y dar falsas alarmas (o avisar dos veces de la misma persona).\n'
                '  - Una persona en la tele, un poster o un reflejo puede contar como persona.\n'
                '  Recomendado: modo una persona (tecla M).')


def ascii(texto):
    """cv2.putText no dibuja tildes ni ñ."""
    return unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode()


def escribir(img, texto, xy, escala=0.6, color=(255, 255, 255), grosor=1):
    texto, (x, y) = ascii(texto), xy
    # Borde negro dibujando el texto desplazado (en OpenCV 5 un trazo más grueso ensancha el texto).
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, texto, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor, cv2.LINE_AA)
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar_esqueleto(img, puntos, caja, color):
    x1, y1, x2, y2 = map(int, caja)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    for a, b in ESQUELETO:
        if puntos[a][2] >= rc.CONF_KP_MIN and puntos[b][2] >= rc.CONF_KP_MIN:
            cv2.line(img, tuple(map(int, puntos[a][:2])), tuple(map(int, puntos[b][:2])), color, 3, cv2.LINE_AA)
    for x, y, c in puntos:
        if c >= rc.CONF_KP_MIN:
            cv2.circle(img, (int(x), int(y)), 4, (255, 255, 255), -1, cv2.LINE_AA)


def dibujar_zonas(img, zonas, en_curso):
    h, w = img.shape[:2]
    capa = img.copy()
    for z in zonas:
        pts = np.array([(int(x * w), int(y * h)) for x, y in z], np.int32)
        cv2.fillPoly(capa, [pts], (200, 120, 40))
        cv2.polylines(img, [pts], True, (255, 170, 60), 2)
    cv2.addWeighted(capa, 0.25, img, 0.75, 0, img)
    for z in zonas:
        x, y = z[0]
        escribir(img, 'cama/sofa', (int(x * w) + 5, int(y * h) + 20), 0.5, (255, 200, 120))
    if en_curso:
        pts = [(int(x * w), int(y * h)) for x, y in en_curso]
        for p in pts:
            cv2.circle(img, p, 5, (255, 170, 60), -1)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 170, 60), 2)


def dibujar_modo(img, modo, n_personas, aviso_modo):
    h, w = img.shape[:2]
    etiqueta = 'MODO: 1 persona' if modo == 'una' else 'MODO: varias personas'
    escribir(img, etiqueta, (w - 250, 95), 0.6, (255, 255, 255), 1)
    escribir(img, 'Pulsa M para cambiar de modo', (w - 250, 118), 0.5, (200, 200, 200), 1)
    if modo == 'una' and n_personas > 1:
        escribir(img, f'Hay {n_personas} personas: se sigue solo a la mas cercana (M = varias)',
                 (12, 125), 0.55, (0, 220, 255))
    elif modo == 'varias':
        escribir(img, 'Varias personas: menos fiable si se cruzan o se tapan', (12, 125), 0.55, (0, 220, 255))
    if aviso_modo:
        lineas = AVISO_VARIAS.split('\n')
        y0 = h // 2 - 20 * len(lineas)
        cv2.rectangle(img, (40, y0 - 35), (w - 40, y0 + 30 * len(lineas)), (0, 120, 200), -1)
        for i, linea in enumerate(lineas):
            escribir(img, linea, (60, y0 + 30 * i), 0.6 if i else 0.7, (255, 255, 255), 2 if i == 0 else 1)


def dibujar_panel(img, d, t_aviso, fps, aviso_activo, marcando):
    h, w = img.shape[:2]
    color = COLOR[d.estado]
    cv2.rectangle(img, (0, 0), (w, 70), color, -1)
    titulo = {rc.NORMAL: 'NORMAL', rc.DUDA: 'DUDA - posible caida', rc.CAIDA: 'CAIDA - AVISO ENVIADO'}[d.estado]
    escribir(img, titulo, (12, 32), 0.9, (255, 255, 255), 2)
    escribir(img, d.motivo, (12, 60), 0.6)
    if d.estado in (rc.DUDA, rc.CAIDA):
        # Barra de progreso hasta el aviso
        progreso = min(d.segundos / t_aviso, 1.0) if t_aviso else 1.0
        cv2.rectangle(img, (w - 260, 20), (w - 20, 44), (255, 255, 255), 2)
        cv2.rectangle(img, (w - 258, 22), (w - 258 + int(236 * progreso), 42), (255, 255, 255), -1)
        escribir(img, f'{d.segundos:4.1f} / {t_aviso:g} s', (w - 255, 64), 0.55)

    lineas = [f'postura: {d.postura}', f'FPS: {fps:4.1f}']
    if d.medidas is not None:
        ang = f'{d.medidas.angulo:.0f} grados' if d.medidas.angulo is not None else '-'
        alt = f'{d.alto_rel:.2f}' if d.alto_rel is not None else '-'
        lineas[1:1] = [f'tronco: {ang}', f'altura/de pie: {alt}', f'bajada: {d.velocidad:+.2f} alturas/s']
    for i, texto in enumerate(lineas):
        escribir(img, texto, (12, h - 20 - 24 * (len(lineas) - 1 - i)), 0.55)

    if aviso_activo:
        cv2.rectangle(img, (w // 2 - 290, h // 2 - 45), (w // 2 + 290, h // 2 + 45), COLOR[rc.CAIDA], -1)
        escribir(img, 'AVISO ENVIADO AL FAMILIAR', (w // 2 - 250, h // 2 - 5), 0.9, (255, 255, 255), 2)
        escribir(img, 'Pulsa R cuando este atendido', (w // 2 - 200, h // 2 + 30), 0.6)
    if marcando:
        escribir(img, 'MARCANDO ZONA: clic izq = punto, clic der = cerrar', (12, 100), 0.6, (255, 200, 120), 2)


def enviar_aviso(d, otras_personas=0):
    """Aviso simulado. Aquí iría la notificación real (SMS, app) al familiar o a teleasistencia.
    Nunca se llama al 112: decide la persona que recibe el aviso."""
    hora = datetime.now().strftime('%H:%M:%S')
    extra = f' Hay {otras_personas} persona(s) más en la imagen.' if otras_personas else ''
    print(f'[{hora}] AVISO al contacto: posible caída. {d.motivo}.{extra} Llame para comprobar.', flush=True)


def resetear_seguimiento(modelo):
    """Borra los números de seguimiento de ByteTrack (al cambiar de modo o al atender un aviso)."""
    for tracker in getattr(modelo.predictor, 'trackers', None) or []:
        tracker.reset()


def cargar_zonas():
    if ZONAS_JSON.is_file():
        return json.loads(ZONAS_JSON.read_text(encoding='utf-8'))
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camara', type=int, default=0, help='índice de la webcam')
    p.add_argument('--video', type=Path, help='usar un fichero de vídeo en vez de la webcam')
    p.add_argument('--modelo', default=str(ROOT / 'yolo26s-pose.pt'), help='pesos del modelo de pose (p. ej. best.pt)')
    p.add_argument('--t-aviso', type=float, default=rc.T_SUELO_AVISO, help='segundos en el suelo antes de avisar')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25, help='confianza mínima de detección de persona')
    p.add_argument('--device', default=None, help='0 = GPU, cpu = CPU (por defecto, automático)')
    p.add_argument('--guardar', type=Path, help='guardar el vídeo con la decisión (solo con --video)')
    p.add_argument('--sin-ventana', action='store_true', help='no mostrar ventana (procesar un --video)')
    p.add_argument('--modo', choices=('una', 'varias'), default='una',
                   help='una persona (recomendado) o varias personas (ver inconvenientes con --help)')
    args = p.parse_args()

    if args.guardar and not args.video:
        sys.exit('Norma 2: con la webcam no se graba vídeo. --guardar solo funciona con --video.')
    if args.sin_ventana and not args.video:
        sys.exit('--sin-ventana solo tiene sentido con --video.')

    modelo = YOLO(args.modelo)
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
        fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0
    else:
        cap = cv2.VideoCapture(args.camara, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
        fps_video = None
    if not cap.isOpened():
        sys.exit(f'No se pudo abrir {"el vídeo " + str(args.video) if args.video else "la cámara " + str(args.camara)}')

    zonas = cargar_zonas()
    modo = args.modo

    def nuevo_sistema():
        if modo == 'una':
            return rc.DetectorCaidas(t_suelo_aviso=args.t_aviso, zonas_descanso=zonas)
        return rc.SeguidorPersonas(t_suelo_aviso=args.t_aviso, zonas_descanso=zonas)

    sistema = nuevo_sistema()
    aviso_modo_hasta = 0.0
    if modo == 'varias':
        print(AVISO_VARIAS)
        aviso_modo_hasta = time.monotonic() + T_AVISO_MODO
    estado = {'marcando': False, 'en_curso': [], 'tam': (1, 1)}

    def raton(evento, x, y, *_):
        if not estado['marcando']:
            return
        w, h = estado['tam']
        if evento == cv2.EVENT_LBUTTONDOWN:
            estado['en_curso'].append((x / w, y / h))
        elif evento == cv2.EVENT_RBUTTONDOWN:
            if len(estado['en_curso']) >= 3:
                zonas.append(estado['en_curso'])
            estado['en_curso'], estado['marcando'] = [], False

    ventana = 'Deteccion de caidas'
    if not args.sin_ventana:
        cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(ventana, raton)

    escritor = None
    privacidad = aviso_activo = False
    n_frame, t0, fps = 0, time.monotonic(), 0.0
    ultimo = time.monotonic()
    print(f'Modelo: {args.modelo} | modo: {modo} | aviso a los {args.t_aviso:g} s | zonas: {len(zonas)}')
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video:
                    break
                continue
            h, w = frame.shape[:2]
            # Reloj: tiempo real con la webcam; tiempo del vídeo con un fichero.
            t = n_frame / fps_video if fps_video else time.monotonic() - t0
            n_frame += 1

            # Modo una: detección simple. Modo varias: detección + seguimiento (número por persona).
            opciones = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
            if modo == 'una':
                res = modelo.predict(frame, **opciones)[0]
            else:
                res = modelo.track(frame, persist=True, tracker='bytetrack.yaml', **opciones)[0]
            dets = []
            if res.boxes is not None and res.keypoints is not None and len(res.boxes):
                cajas = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                puntos = res.keypoints.data.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else [None] * len(cajas)
                dets = [(ids[i], cajas[i], puntos[i], confs[i]) for i in range(len(cajas))]

            # dibujables: (etiqueta, caja, puntos, color); decisiones: [(etiqueta, Decision)]
            dibujables, decisiones = [], []
            if modo == 'una':
                persona = rc.elegir_persona([(c, pts, cf) for _, c, pts, cf in dets])
                if persona is None:
                    d = sistema.actualizar(t)
                else:
                    d = sistema.actualizar(t, persona[1], persona[0], w, h)
                    dibujables.append(('', persona[0], persona[1], COLOR[d.estado]))
                decisiones.append(('', d))
            else:
                for pid, p in sistema.actualizar(t, dets, w, h).items():
                    d = p['decision']
                    if d is not None:
                        decisiones.append((f'P{pid}', d))
                    if p['caja'] is not None:
                        color = COLOR[d.estado] if d is not None else GRIS
                        texto = f'P{pid} {d.estado}' if d is not None else f'P{pid} nueva'
                        if d is not None and d.estado != rc.NORMAL:
                            texto += f' {d.segundos:.0f}s'
                        dibujables.append((texto, p['caja'], p['puntos'], color))

            for etiqueta, d in decisiones:
                quien = f'{etiqueta}: ' if etiqueta else ''
                if d.evento == 'AVISO':
                    if aviso_activo:   # un solo aviso hasta que se atienda (evita duplicados por cambio de número)
                        print(f'[{datetime.now():%H:%M:%S}] {quien}posible caída (aviso ya enviado, pendiente de atender).')
                    else:
                        aviso_activo = True
                        otras = sum(1 for e, o in decisiones if e != etiqueta and o.postura != 'sin_persona')
                        enviar_aviso(d if not etiqueta else rc.Decision(d.estado, quien + d.motivo), otras)
                elif d.evento == 'CAIDA_RECUPERADA':
                    print(f'[{datetime.now():%H:%M:%S}] {quien}caída con recuperación (se levantó sola). Sin aviso.')
                elif d.evento == 'LEVANTADA_TRAS_AVISO':
                    print(f'[{datetime.now():%H:%M:%S}] {quien}se ha levantado tras el aviso.')

            # El panel muestra la situación más grave (CAIDA > DUDA > NORMAL).
            if decisiones:
                etiqueta, d = max(decisiones, key=lambda e: (GRAVEDAD[e[1].estado], e[1].segundos))
                if etiqueta:
                    d = rc.Decision(d.estado, f'{etiqueta}: {d.motivo}', d.postura, d.segundos,
                                    d.velocidad, d.alto_rel, medidas=d.medidas)
            elif dibujables:
                d = rc.Decision(rc.NORMAL, f'persona nueva: comprobando ({rc.T_ESTABLE:g} s antes de aplicar reglas)')
            else:
                d = rc.Decision(rc.NORMAL, 'sin persona')

            # Dibujo: se escala a ANCHO_PANTALLA (las reglas ya han usado la imagen original).
            k = ANCHO_PANTALLA / w
            lienzo = cv2.resize(frame, (ANCHO_PANTALLA, round(h * k)))
            if privacidad:
                lienzo[:] = 0
            dibujar_zonas(lienzo, zonas, estado['en_curso'])
            for texto, caja, pts, color in dibujables:
                pts_dib = pts.copy()
                pts_dib[:, :2] *= k
                caja_dib = np.asarray(caja) * k
                dibujar_esqueleto(lienzo, pts_dib, caja_dib, color)
                if texto:
                    escribir(lienzo, texto, (int(caja_dib[0]), max(int(caja_dib[1]) - 8, 90)), 0.6, color, 2)
            ahora = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(ahora - ultimo, 1e-3)  # media suavizada
            ultimo = ahora
            dibujar_panel(lienzo, d, args.t_aviso, fps, aviso_activo, estado['marcando'])
            dibujar_modo(lienzo, modo, len(dets), time.monotonic() < aviso_modo_hasta)
            estado['tam'] = lienzo.shape[1], lienzo.shape[0]  # el ratón marca sobre lo que se ve

            if args.guardar:
                if escritor is None:
                    args.guardar.parent.mkdir(parents=True, exist_ok=True)
                    escritor = cv2.VideoWriter(str(args.guardar), cv2.VideoWriter_fourcc(*'mp4v'), fps_video,
                                               (lienzo.shape[1], lienzo.shape[0]))
                escritor.write(lienzo)
            if args.sin_ventana:
                continue

            cv2.imshow(ventana, lienzo)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord('q'), 27):
                break
            elif tecla == ord('z'):
                estado['marcando'], estado['en_curso'] = True, []
            elif tecla == ord('c'):
                zonas.clear()
            elif tecla == ord('s'):
                ZONAS_JSON.parent.mkdir(parents=True, exist_ok=True)
                ZONAS_JSON.write_text(json.dumps(zonas, indent=2), encoding='utf-8')
                print(f'Zonas guardadas en {ZONAS_JSON.relative_to(ROOT)}')
            elif tecla == ord('p'):
                privacidad = not privacidad
            elif tecla == ord('r'):
                # La persona de guardia ha atendido el aviso: se reinicia el sistema.
                resetear_seguimiento(modelo)
                sistema = nuevo_sistema()
                aviso_activo = False
                print(f'[{datetime.now():%H:%M:%S}] Aviso atendido. Vuelta a NORMAL.')
            elif tecla == ord('m'):
                # Cambiar de modo: las reglas empiezan de cero (el historial no sirve en el otro modo).
                modo = 'varias' if modo == 'una' else 'una'
                resetear_seguimiento(modelo)
                sistema = nuevo_sistema()
                aviso_activo = False
                print(f'[{datetime.now():%H:%M:%S}] Cambio a modo {modo}.')
                if modo == 'varias':
                    print(AVISO_VARIAS)
                    aviso_modo_hasta = time.monotonic() + T_AVISO_MODO
                else:
                    aviso_modo_hasta = 0.0
    finally:
        cap.release()
        if escritor is not None:
            escritor.release()
            print(f'Vídeo guardado en {args.guardar}')
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
