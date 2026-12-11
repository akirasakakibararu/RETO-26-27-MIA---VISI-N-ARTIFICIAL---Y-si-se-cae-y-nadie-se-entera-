# ¿Y si se cae y nadie se entera?

Reto 26-27 · MIA · Visión artificial.

Sistema de detección de caídas para personas mayores que viven solas. Una cámara fija observa la habitación, un modelo de pose localiza los 17 puntos del cuerpo y unas reglas propias deciden si ha habido una caída. Si la hay, se avisa a un familiar o a la persona de guardia de teleasistencia, que llama y decide qué hacer.

```
Fotograma → Modelo de pose (YOLO26-pose) → 17 puntos + confianza → Reglas → ¿Caída? → Aviso a una persona
```

## Normas del sistema

1. Avisa a una persona. **Nunca llama al 112** por su cuenta.
2. No graba vídeo ni reconoce caras.
3. Los 17 puntos siguen siempre el orden COCO (el 11 es la cadera izquierda).
4. Los vídeos de test no se usan para ajustar las reglas.
5. Se declara para qué y con qué rol se ha usado IA.

## Orden de los 17 puntos (COCO)

| # | Punto | # | Punto | # | Punto |
|---|---|---|---|---|---|
| 0 | nose | 6 | right_shoulder | 12 | right_hip |
| 1 | left_eye | 7 | left_elbow | 13 | left_knee |
| 2 | right_eye | 8 | right_elbow | 14 | right_knee |
| 3 | left_ear | 9 | left_wrist | 15 | left_ankle |
| 4 | right_ear | 10 | right_wrist | 16 | right_ankle |
| 5 | left_shoulder | 11 | left_hip | | |

## Estructura

```
├── scripts/
│   ├── 00_probar_conexion.py        # Comprueba el acceso a Harvard Dataverse
│   ├── 01_explorar_dataverse.py     # Lista los ficheros del dataset FallVision
│   ├── 02_descargar_videos.py       # Descarga reanudable con verificación MD5
│   ├── 03_extraer_videos.py         # Extrae los .rar (7-Zip) y genera el catálogo
│   ├── 05_generar_keypoints.py      # Extracción de pose (versión 1)
│   ├── 05_generar_keypoints_v2.py   # Extracción de pose + ByteTrack, reanudable
│   ├── 06_evaluar_reglas.py         # Aplica las reglas a los CSV de keypoints y mide aciertos
│   ├── 07_caidas_webcam.py          # Demo en directo con la webcam
│   ├── 08_catalogo_sinteticos.py    # Catálogo de los vídeos sintéticos de la clase
│   ├── 09_repartir.py               # Reparto train / val / test por grupos (persona o habitación)
│   ├── reglas_caida.py              # Reglas de caída con zona de duda (NORMAL/DUDA/CAIDA)
│   └── descargar_fallvision.py
├── config/zonas.json                # Zonas de cama/sofá marcadas en la webcam (se crea con la tecla S)
├── docs/definicion_caida.md         # Qué es una caída y por qué cada umbral
├── resultados/                      # Salidas de la evaluación de reglas
├── datasets/fallvision/
│   ├── metadata/                    # Catálogo de vídeos (fps, resolución, postura, etiqueta)
│   ├── benchmarks/                  # Comparativa de configuraciones (imgsz, conf, fps)
│   └── pose_v2/                     # Keypoints extraídos (CSV/JSON)
├── original/posture-aware-fall-detection-main/   # Proyecto de referencia (licencia MIT)
├── videos/
│   ├── prueba.mp4                   # Vídeo sintético de ejemplo
│   └── sinteticos/                  # Vídeos sintéticos de la clase
│       ├── catalogo.csv             # Una fila por vídeo: etiqueta, grupo, reparto, tiempos, fuente
│       ├── caida/                   # 19 vídeos con caída
│       └── nocaida/                 # 29 vídeos sin caída
├── extraer_esqueletos.py            # Ejemplo mínimo: vídeo → CSV de keypoints
├── yolo26s-pose.pt                  # Pesos del modelo de pose
└── requirements.txt
```

## Instalación

```bash
conda create -n caidas python=3.12
conda activate caidas
# PyTorch con CUDA (ajustar a la versión de CUDA disponible)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Para extraer los `.rar` de FallVision hace falta [7-Zip](https://www.7-zip.org/).

En Windows, si aparece el error `OMP: Error #15`, definir antes de ejecutar:

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

## Uso

```bash
# 1. Descargar y preparar FallVision (~16 GB, no incluido en el repositorio)
python scripts/00_probar_conexion.py
python scripts/01_explorar_dataverse.py
python scripts/02_descargar_videos.py
python scripts/03_extraer_videos.py

# 2. Extraer keypoints (modo prueba: 12 vídeos)
python scripts/05_generar_keypoints_v2.py --prueba

# 3. Aplicar las reglas y ver aciertos (--detalle: fotograma a fotograma)
python scripts/06_evaluar_reglas.py

# 4. Demo en directo con la webcam (--t-aviso 5 para no esperar 30 s)
python scripts/07_caidas_webcam.py --t-aviso 5
python scripts/07_caidas_webcam.py --t-aviso 5 --modo varias   # ver inconvenientes abajo

# Vídeo con la decisión en pantalla (solo desde fichero: con la webcam no se graba)
python scripts/07_caidas_webcam.py --video videos/prueba.mp4 --guardar resultados/prueba_decision.mp4
```

### Teclas de la demo

| Tecla | Acción |
|---|---|
| `Z` | Marcar una zona de cama/sofá (clic izquierdo añade puntos, clic derecho la cierra) |
| `S` | Guardar las zonas en `config/zonas.json` |
| `C` | Borrar las zonas |
| `P` | Modo privacidad: solo el esqueleto sobre fondo negro |
| `R` | Aviso atendido: vuelve a NORMAL |
| `M` | Cambiar entre modo una persona (recomendado) y varias personas |
| `Q` / `Esc` | Salir |

### Modo una persona / varias personas

- **Una persona (por defecto, recomendado):** sigue solo a la persona más grande (la más cercana). Si hay más gente, lo indica en pantalla.
- **Varias personas:** aplica las reglas a cada persona por separado, con seguimiento ByteTrack. Inconvenientes, que el programa muestra al activarlo:
  - si dos personas se cruzan o una queda tapada, el seguimiento puede confundirlas y dar falsas alarmas (o avisar dos veces de la misma persona; se envía un solo aviso hasta que se atienda);
  - una persona en la tele, un póster o un reflejo puede contar como persona (se filtran las detecciones pequeñas, poco seguras o fugaces, pero no siempre).

## Vídeos sintéticos y reparto

Los 48 vídeos de la clase están en `videos/sinteticos/` y se describen en `catalogo.csv`.

```bash
python scripts/08_catalogo_sinteticos.py   # actualiza duración, fps, duplicados (conserva lo escrito a mano)
python scripts/09_repartir.py --ver        # muestra el reparto
```

| Parte | Vídeos | Caída | No caída | Cae y se levanta |
|---|---|---|---|---|
| train | 34 | 13 | 21 | 1 |
| val | 7 | 3 | 4 | 1 |
| test | 7 | 3 | 4 | 1 |

- Se reparte por **grupos**: los vídeos con la misma persona o habitación van juntos.
- Solo en train (no son el cliente o no es su casa): los 3 vídeos con un hombre joven y las 2 caídas fuera de casa.
- **Test no se usa para ajustar nada**: se pasa una sola vez al final.

## Qué no está en el repositorio

- `datasets/fallvision/raw/` y `archives/`: los vídeos de FallVision (16 GB). Se descargan con los scripts 00-03.
- `datasets/fallvision/benchmarks/*/annotated/`: vídeos anotados con el esqueleto. Se regeneran con `05_generar_keypoints_v2.py`.
- `runs/`: salidas de entrenamiento, salvo los `best.pt`.
- `videos/sinteticos/**/*.mp4|.mov`: los vídeos sintéticos de la clase (169 MB). Solo se sube `catalogo.csv`; los vídeos se copian a mano en `videos/sinteticos/caida/` y `videos/sinteticos/nocaida/` respetando las rutas del catálogo.
- `datasets/fallvision/pose_v2/*/annotated/`: vídeos con el esqueleto dibujado (se regeneran con `05_generar_keypoints_v2.py --annotate`).

## Estado

- [x] Descarga y catalogación de FallVision
- [x] Extracción de keypoints con YOLO26-pose + ByteTrack
- [x] Comparativa de configuraciones del modelo de pose
- [ ] Definición de caída para el cliente (plantilla en `docs/`, umbrales provisionales)
- [ ] Vídeos sintéticos y etiquetado
- [x] Reparto train / validación / test por vídeo (`09_repartir.py`: 34 / 7 / 7)
- [ ] Reentrenamiento (`best.pt`)
- [x] Reglas y zona de duda (provisional, pendiente de ajustar con train)
- [ ] Pruebas y análisis de fallos
- [x] Demo con webcam (`07_caidas_webcam.py`)

## Fuentes y licencias

- **FallVision**: dataset de vídeos de caídas y actividades diarias, Harvard Dataverse.
- **UR Fall Detection Dataset**: B. Kwolek y M. Kępski, «Human fall detection on embedded platform using depth maps and wireless accelerometer», *Computer Methods and Programs in Biomedicine*, 117(3), 489-501, 2014. Licencia CC BY-NC-SA 4.0. <https://fenix.ur.edu.pl/mkepski/ds/uf.html>
- **Ultralytics YOLO26-pose**: <https://docs.ultralytics.com>
- **posture-aware-fall-detection**: proyecto de referencia incluido en `original/`, con licencia MIT.
