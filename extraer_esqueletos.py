
from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO

# -----------------------------
# CONFIGURACIÓN
# -----------------------------

VIDEO_PATH = Path("videos/prueba.mp4")
OUTPUT_DIR = Path("datos")
OUTPUT_CSV = OUTPUT_DIR / "prueba_keypoints.csv"

MODEL_PATH = "yolo26s-pose.pt"

IMGSZ = 640
CONF = 0.25

# 17 puntos del esqueleto COCO
KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"No se encuentra el vídeo: {VIDEO_PATH.resolve()}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Obtener información del vídeo
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir el vídeo.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if fps <= 0:
        raise ValueError("No se pudo obtener el FPS del vídeo.")

    print(f"Vídeo: {VIDEO_PATH}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {total_frames}")
    print(f"Duración: {total_frames / fps:.2f} segundos")

    # Cargar modelo
    model = YOLO(MODEL_PATH)

    rows = []

    # Tracking de personas a lo largo del vídeo
    results = model.track(
        source=str(VIDEO_PATH),
        tracker="bytetrack.yaml",
        persist=True,
        stream=True,
        save=True,
        device=0,
        imgsz=IMGSZ,
        conf=CONF,
        verbose=False,
    )

    for frame_idx, result in enumerate(results):
        height, width = result.orig_shape

        boxes = result.boxes
        keypoints = result.keypoints

        if boxes is None or keypoints is None:
            continue

        # Coordenadas de los bounding boxes
        xyxy = boxes.xyxy.cpu().numpy()

        # Coordenadas de los 17 puntos
        points = keypoints.data.cpu().numpy()

        # IDs asignados por ByteTrack
        if boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = [-1] * len(xyxy)

        for person_idx in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[person_idx]

            row = {
                "video": VIDEO_PATH.name,
                "frame": frame_idx,
                "timestamp": frame_idx / fps,
                "track_id": track_ids[person_idx],
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "bbox_width": x2 - x1,
                "bbox_height": y2 - y1,
                "frame_width": width,
                "frame_height": height,
            }

            # Guardar cada punto del esqueleto
            for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
                x, y, confidence = points[person_idx][kp_idx]

                row[f"{kp_name}_x"] = x
                row[f"{kp_name}_y"] = y
                row[f"{kp_name}_conf"] = confidence

                # Coordenadas normalizadas entre 0 y 1
                row[f"{kp_name}_x_norm"] = x / width
                row[f"{kp_name}_y_norm"] = y / height

            rows.append(row)

        if frame_idx % 100 == 0:
            print(
                f"Procesados {frame_idx}/{total_frames} frames"
            )

    # Exportar CSV
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\nExtracción finalizada.")
    print(f"Personas-frame registrados: {len(df)}")
    print(f"CSV guardado en: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
