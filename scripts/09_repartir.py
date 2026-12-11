"""Reparto de los vídeos sintéticos en train / val / test (columna `parte` del catálogo).

Reglas del reparto (enunciado):
  - Por vídeos enteros y por GRUPO: los vídeos con la misma persona o habitación
    (columna `grupo`) van juntos a la misma parte. Si no, el modelo "se sabe la respuesta".
  - Aproximadamente 70 % train, 15 % validación, 15 % test.
  - Se hace ANTES de mirar resultados y no se cambia después.
  - Los vídeos que ya tienen `parte` (p. ej. los marcados "solo train") se respetan.

Además, equilibra caídas y no caídas en cada parte, e intenta que haya un vídeo
de "cae y se levanta" (esperado = registro) en validación y otro en test.
Con la misma semilla el reparto sale siempre igual.

Uso:
    python scripts/09_repartir.py            # reparte solo los vídeos sin parte
    python scripts/09_repartir.py --ver      # solo muestra el reparto actual
    python scripts/09_repartir.py --rehacer  # borra el reparto automático y lo repite (¡no hacerlo tras mirar resultados!)
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
CATALOGO = ROOT / 'videos' / 'sinteticos' / 'catalogo.csv'
PROPORCION = {'val': 0.15, 'test': 0.15}   # el resto, train
SEMILLA = 42
PARTES = ('train', 'val', 'test')


def mostrar(filas):
    usadas = [f for f in filas if f['usar'] == 'si']
    print(f"\n{'parte':6} {'vídeos':>6} {'caída':>6} {'no caída':>9} {'se levanta':>11} {'grupos':>7}")
    for p in PARTES + ('',):
        fs = [f for f in usadas if f['parte'] == p]
        if not fs:
            continue
        print(f"{p or '(sin)':6} {len(fs):6} {sum(f['etiqueta'] == 'caida' for f in fs):6} "
              f"{sum(f['etiqueta'] == 'no_caida' for f in fs):9} {sum(f['esperado'] == 'registro' for f in fs):11} "
              f"{len({f['grupo'] for f in fs}):7}")
    # Comprobación: ningún grupo repartido entre varias partes
    partes_por_grupo = defaultdict(set)
    for f in usadas:
        partes_por_grupo[f['grupo']].add(f['parte'])
    rotos = {g: p for g, p in partes_por_grupo.items() if len(p) > 1}
    if rotos:
        print('\nATENCIÓN: grupos repartidos entre varias partes:', rotos)
    for p in ('val', 'test'):
        print(f'\n{p}:')
        for f in sorted((f for f in usadas if f['parte'] == p), key=lambda f: f['video_id']):
            print(f"  {f['etiqueta']:8} {f['esperado']:8} {f['video_id']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ver', action='store_true')
    ap.add_argument('--rehacer', action='store_true')
    args = ap.parse_args()

    with CATALOGO.open(encoding='utf-8-sig', newline='') as f:
        filas = list(csv.DictReader(f))
    campos = list(filas[0])

    if args.ver:
        mostrar(filas)
        return
    if args.rehacer:
        for f in filas:
            if 'solo train' not in f['notas']:
                f['parte'] = ''

    usadas = [f for f in filas if f['usar'] == 'si']
    grupos = defaultdict(list)
    for f in usadas:
        grupos[f['grupo']].append(f)

    # Grupos ya asignados (por decisión previa) se respetan: todo el grupo a esa parte.
    fijos = {}
    for g, fs in grupos.items():
        partes = {f['parte'] for f in fs if f['parte']}
        if len(partes) > 1:
            sys.exit(f'El grupo {g} tiene vídeos en partes distintas: {partes}. Corrígelo en el catálogo.')
        if partes:
            fijos[g] = partes.pop()
    pendientes = [g for g in grupos if g not in fijos]
    if not pendientes:
        print('Todos los vídeos tienen parte. Nada que repartir (usa --ver para mostrarlo).')
        mostrar(filas)
        return

    # Objetivo por parte y etiqueta, sobre el total de vídeos usables.
    total = Counter(f['etiqueta'] for f in usadas)
    objetivo = {p: {e: round(n * PROPORCION[p]) for e, n in total.items()} for p in PROPORCION}
    actual = {p: Counter() for p in PARTES}
    for g, p in fijos.items():
        for f in grupos[g]:
            actual[p][f['etiqueta']] += 1

    rng = random.Random(SEMILLA)
    rng.shuffle(pendientes)
    # Primero los grupos de "cae y se levanta", para repartir uno a val y otro a test.
    pendientes.sort(key=lambda g: not any(f['esperado'] == 'registro' for f in grupos[g]))
    registro_en = Counter()

    asignacion = {}
    for g in pendientes:
        cuenta = Counter(f['etiqueta'] for f in grupos[g])
        es_registro = any(f['esperado'] == 'registro' for f in grupos[g])
        elegido = 'train'
        for p in ('test', 'val'):
            cabe = all(actual[p][e] + n <= objetivo[p].get(e, 0) for e, n in cuenta.items())
            if cabe and not (es_registro and registro_en[p]):
                elegido = p
                break
        asignacion[g] = elegido
        actual[elegido].update(cuenta)
        if es_registro:
            registro_en[elegido] += 1

    for f in usadas:
        if f['grupo'] in asignacion:
            f['parte'] = asignacion[f['grupo']]

    with CATALOGO.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f'Reparto guardado en {CATALOGO.relative_to(ROOT)} (semilla {SEMILLA}).')
    mostrar(filas)


if __name__ == '__main__':
    main()
