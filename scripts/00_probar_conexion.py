
import requests

BASE_URL = "https://dataverse.harvard.edu"
DOI = "doi:10.7910/DVN/75QPKK"

tests = {
    "API VERSION":
        f"{BASE_URL}/api/info/version",

    "DATASET SIN BARRA":
        f"{BASE_URL}/api/datasets/:persistentId"
        f"?persistentId={DOI}",

    "DATASET CON BARRA":
        f"{BASE_URL}/api/datasets/:persistentId/"
        f"?persistentId={DOI}",

    "LISTADO DE ARCHIVOS":
        f"{BASE_URL}/api/datasets/:persistentId/"
        f"versions/:latest-published/files"
        f"?persistentId={DOI}",

    "BUSCADOR":
        f"{BASE_URL}/api/search?q=FallVision&type=dataset",

    "EXPORTACION JSON":
        f"{BASE_URL}/api/datasets/export"
        f"?exporter=dataverse_json&persistentId={DOI}",
}

for name, url in tests.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    try:
        response = requests.get(
            url,
            headers={"Accept": "application/json"},
            timeout=30
        )

        print(f"URL: {response.url}")
        print(f"HTTP: {response.status_code}")
        print(f"Content-Type: {response.headers.get('Content-Type')}")
        print(f"Respuesta:\n{response.text[:600]}")

    except requests.RequestException as error:
        print(f"ERROR: {error}")
