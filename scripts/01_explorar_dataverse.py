
from pathlib import Path
import json
import csv
import requests

# ==========================================
# CONFIGURACIÓN
# ==========================================

BASE_URL = "https://dataverse.harvard.edu"
DOI = "doi:10.7910/DVN/75QPKK"

API_URL = f"{BASE_URL}/api/datasets/:persistentId/"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets" / "fallvision" / "metadata"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def format_size(size):
    size = float(size)

    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"

        size /= 1024


def main():
    print("=" * 75)
    print("EXPLORACIÓN DEL DATASET FALLVISION")
    print("=" * 75)

    print("\nCargando metadatos locales de Harvard Dataverse...")

    metadata_path = OUTPUT_DIR / "dataverse_metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8-sig") as f:
        metadata = json.load(f)

    if metadata.get("status") != "OK":
        raise RuntimeError(
            f"Respuesta inesperada: {metadata}"
        )

    # Guardar metadatos completos
    metadata_path = OUTPUT_DIR / "dataverse_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    version = metadata["data"]["latestVersion"]
    files = version["files"]

    print(f"\nDOI: {DOI}")

    print(
        f"Versión: "
        f"{version.get('versionNumber')}."
        f"{version.get('versionMinorNumber')}"
    )

    print(f"Archivos encontrados: {len(files)}")

    rows = []
    total_size = 0

    print("\n" + "=" * 75)
    print("ARCHIVOS DISPONIBLES")
    print("=" * 75)

    for index, file_info in enumerate(files, start=1):

        datafile = file_info["dataFile"]

        file_id = datafile["id"]
        filename = datafile["filename"]

        directory = (
            file_info.get("directoryLabel") or ""
        )

        filesize = datafile.get("filesize", 0)

        description = (
            file_info.get("description")
            or datafile.get("description")
            or ""
        )

        content_type = datafile.get("contentType", "")

        checksum = datafile.get("checksum") or {}

        download_url = (
            f"{BASE_URL}/api/access/datafile/{file_id}"
        )

        total_size += filesize

        row = {
            "id": file_id,
            "filename": filename,
            "directory": directory,
            "size_bytes": filesize,
            "size_readable": format_size(filesize),
            "content_type": content_type,
            "description": description,
            "restricted": file_info.get("restricted", False),
            "checksum_type": checksum.get("type", ""),
            "checksum_value": checksum.get("value", ""),
            "download_url": download_url,
        }

        rows.append(row)

        print(f"\n[{index}/{len(files)}] {filename}")
        print(f"  ID:         {file_id}")
        print(f"  Directorio: {directory}")
        print(f"  Tamaño:     {format_size(filesize)}")
        print(f"  Tipo:       {content_type}")
        print(f"  Restringido: {row['restricted']}")

        if description:
            print(f"  Descripción: {description}")

    # Exportar catálogo a CSV
    csv_path = OUTPUT_DIR / "dataverse_files.csv"

    if not rows:
        raise RuntimeError(
            "El dataset no contiene archivos."
        )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    # Exportar catálogo a JSON
    json_path = OUTPUT_DIR / "dataverse_files.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            rows,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 75)
    print("RESUMEN")
    print("=" * 75)

    print(f"Archivos totales: {len(rows)}")
    print(f"Tamaño total: {format_size(total_size)}")

    print("\nArchivos generados:")
    print(f"  {metadata_path}")
    print(f"  {csv_path}")
    print(f"  {json_path}")

    print("\nExploración finalizada correctamente.")


if __name__ == "__main__":
    main()
