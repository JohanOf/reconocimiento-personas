"""Recorta rostros de desconocidos_calibracion y desconocidos_prueba con YuNet. Python >=3.10."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

from capturar_rostros import (
    CARPETA_SCRIPT,
    MODELO_DEFECTO,
    RAIZ_PROYECTO,
    recortar_rostro,
    sha256,
)

EXTENSIONES_IMAGEN = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
PARTICIONES_DESCONOCIDOS = ('desconocidos_calibracion', 'desconocidos_prueba')
ENTRADA_DEFECTO = RAIZ_PROYECTO / 'dataset'
SALIDA_DEFECTO = RAIZ_PROYECTO / 'dataset' / 'desconocidos_recortados'


def descubrir_imagenes(raiz, particiones=PARTICIONES_DESCONOCIDOS):
    """Recorre <raiz>/<particion>/<actor>/* y devuelve (particion, actor, lista_imagenes)."""
    trabajos = []
    for particion in particiones:
        carpeta_particion = raiz / particion
        if not carpeta_particion.is_dir():
            print(f'AVISO: no existe la carpeta {carpeta_particion}')
            continue
        for actor_dir in sorted(p for p in carpeta_particion.iterdir() if p.is_dir()):
            imagenes = sorted(
                p for p in actor_dir.rglob('*')
                if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
            )
            if imagenes:
                trabajos.append((particion, actor_dir.name, imagenes))
    return trabajos


def leer_imagen(ruta, cv2, np):
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    if datos.size == 0:
        return None
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def guardar_jpg(ruta, imagen, cv2, calidad=95):
    ok, buffer = cv2.imencode('.jpg', imagen, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    if not ok:
        return False
    buffer.tofile(str(ruta))
    return True


def procesar_actor(particion, actor, imagenes, destino, detector, cv2, np, args):
    filas = []
    motivos = Counter()
    for indice, ruta in enumerate(imagenes):
        motivos['total_origen'] += 1
        frame = leer_imagen(ruta, cv2, np)
        if frame is None:
            motivos['no_leida'] += 1
            continue
        alto, ancho = frame.shape[:2]
        escala = min(1.0, args.max_lado / max(alto, ancho))
        pequeno = (
            cv2.resize(frame, (max(1, round(ancho * escala)), max(1, round(alto * escala))))
            if escala < 1
            else frame
        )
        ph, pw = pequeno.shape[:2]
        detector.setInputSize((pw, ph))
        _, caras = detector.detect(pequeno)
        if caras is None or len(caras) == 0:
            motivos['sin_rostro'] += 1
            continue
        # No elegimos la cara mayor: en fotos grupales podría corresponder a otra persona.
        if len(caras) != 1:
            motivos['varios_rostros'] += 1
            continue
        cara = caras[0]
        caja = [
            float(cara[0]) * ancho / pw,
            float(cara[1]) * alto / ph,
            float(cara[2]) * ancho / pw,
            float(cara[3]) * alto / ph,
        ]
        if min(caja[2:]) < args.min_rostro:
            motivos['rostro_pequeno'] += 1
            continue
        recorte, limites = recortar_rostro(frame, caja, args.margen)
        if recorte.size == 0:
            motivos['recorte_vacio'] += 1
            continue
        nombre = f'{actor}_{indice:04d}_{ruta.stem}.jpg'
        archivo = destino / nombre
        if not guardar_jpg(archivo, recorte, cv2, calidad=95):
            raise RuntimeError(f'No se pudo guardar {archivo}')
        filas.append({
            'particion': particion,
            'actor': actor,
            'imagen': archivo.relative_to(args.salida).as_posix(),
            'imagen_origen': ruta.relative_to(args.entrada).as_posix(),
            'confianza_detector': round(float(cara[-1]), 5),
            'caja_recorte': json.dumps(limites),
        })
        motivos['guardados'] += 1
    return filas, dict(motivos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--entrada',
        type=Path,
        default=ENTRADA_DEFECTO,
        help=f'Carpeta que contiene desconocidos_calibracion y desconocidos_prueba (por defecto: {ENTRADA_DEFECTO})',
    )
    parser.add_argument(
        '--salida',
        type=Path,
        default=SALIDA_DEFECTO,
        help=f'Carpeta donde se guardarán los recortes (por defecto: {SALIDA_DEFECTO})',
    )
    parser.add_argument(
        '--modelo',
        type=Path,
        default=MODELO_DEFECTO,
        help=f'Ruta al detector YuNet ONNX (por defecto: {MODELO_DEFECTO.name})',
    )
    parser.add_argument('--margen', type=float, default=0.15, help='Margen por lado respecto a la caja (por defecto: 0.15)')
    parser.add_argument('--confianza', type=float, default=0.9, help='Umbral del detector YuNet (por defecto: 0.9)')
    parser.add_argument('--min-rostro', type=int, default=80, help='Lado mínimo de la caja original en píxeles')
    parser.add_argument('--max-lado', type=int, default=640, help='Máximo lado para detectar; se recorta el original')
    parser.add_argument(
        '--solo-nuevos',
        action='store_true',
        help='Omite carpetas <particion>/<actor> que ya tienen recortes en la salida',
    )
    parser.add_argument(
        '--sobrescribir',
        action='store_true',
        help='Elimina los recortes .jpg previos en las carpetas destino antes de extraer',
    )
    parser.add_argument('--listar', action='store_true', help='Solo muestra las carpetas e imágenes encontradas')
    args = parser.parse_args()

    if args.solo_nuevos and args.sobrescribir:
        parser.error('No uses --solo-nuevos y --sobrescribir al mismo tiempo.')
    if not args.entrada.is_dir():
        parser.error('La carpeta de entrada no existe.')
    if not (
        math.isfinite(args.margen)
        and 0 <= args.margen <= 1
        and 0 < args.confianza <= 1
        and args.min_rostro > 0
        and args.max_lado > 0
    ):
        parser.error('Revisa margen, confianza y tamaños.')

    trabajos_todos = descubrir_imagenes(args.entrada)
    if not trabajos_todos:
        parser.error(
            'No se encontraron imágenes en desconocidos_calibracion ni desconocidos_prueba.'
        )

    actores_por_particion = {}
    for particion, actor, _ in trabajos_todos:
        actores_por_particion.setdefault(particion, set()).add(actor)
    if len(PARTICIONES_DESCONOCIDOS) == 2:
        repetidos = (
            actores_por_particion.get(PARTICIONES_DESCONOCIDOS[0], set())
            & actores_por_particion.get(PARTICIONES_DESCONOCIDOS[1], set())
        )
        if repetidos:
            parser.error(
                f'Hay actores repetidos entre calibración y prueba: {sorted(repetidos)}. '
                'Separa las identidades para evitar fuga de datos.'
            )

    trabajos = trabajos_todos
    if args.solo_nuevos:
        pendientes, omitidos = [], []
        for item in trabajos_todos:
            particion, actor, _ = item
            destino = args.salida / particion / actor
            if destino.exists() and any(destino.iterdir()):
                omitidos.append((particion, actor))
            else:
                pendientes.append(item)
        for particion, actor in omitidos:
            print(f'OMITIDO (ya tiene archivos): {particion}/{actor}')
        trabajos = pendientes
        if not trabajos:
            print('No hay carpetas nuevas por procesar.')
            return

    for particion, actor, imagenes in trabajos:
        print(f'{particion} | {actor} | {len(imagenes)} imágenes')

    if args.listar:
        return

    if not args.modelo or not args.modelo.is_file():
        parser.error('Indica --modelo con el archivo YuNet .onnx.')

    # Verificar que no haya imágenes duplicadas entre calibración y prueba.
    vistos = {}
    for particion, actor, imagenes in trabajos_todos:
        for ruta in imagenes:
            digest = sha256(ruta)
            if digest in vistos and vistos[digest][0] != particion:
                parser.error(
                    f'Imagen duplicada entre particiones: {ruta} y {vistos[digest][1]}.'
                )
            vistos.setdefault(digest, (particion, str(ruta)))

    destinos_objetivo = [args.salida / particion / actor for particion, actor, _ in trabajos]
    con_archivos = [d for d in destinos_objetivo if d.exists() and any(d.iterdir())]
    if con_archivos and not args.sobrescribir:
        listado = ', '.join(str(d) for d in con_archivos[:5])
        parser.error(
            f'Ya existen archivos en carpetas destino ({listado}). '
            'Usa --solo-nuevos para omitirlas o --sobrescribir para reemplazar los recortes previos.'
        )

    import cv2
    import numpy as np

    detector = cv2.FaceDetectorYN.create(str(args.modelo), '', (320, 320), args.confianza, 0.3, 5000)
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.sobrescribir:
        for destino in con_archivos:
            for previo in destino.glob('*.jpg'):
                previo.unlink()

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        particiones=list(PARTICIONES_DESCONOCIDOS),
        opencv_version=cv2.__version__,
        modelo_sha256=sha256(args.modelo),
    )
    (args.salida / 'config_extraccion_desconocidos.json').write_text(
        json.dumps(config, indent=2), encoding='utf-8'
    )

    pares_procesados = {(particion, actor) for particion, actor, _ in trabajos}
    campos = ['particion', 'actor', 'imagen', 'imagen_origen', 'confianza_detector', 'caja_recorte']
    manifest_ruta = args.salida / 'manifest_desconocidos.csv'
    filas_conservadas = []
    if manifest_ruta.is_file():
        with manifest_ruta.open('r', newline='', encoding='utf-8-sig') as f:
            for fila in csv.DictReader(f):
                if (fila.get('particion'), fila.get('actor')) not in pares_procesados:
                    filas_conservadas.append(fila)

    resumen_campos = [
        'particion',
        'actor',
        'total_origen',
        'guardados',
        'sin_rostro',
        'varios_rostros',
        'rostro_pequeno',
        'no_leida',
        'recorte_vacio',
    ]
    resumen_ruta = args.salida / 'resumen_desconocidos.csv'
    resumen_conservado = {}
    if resumen_ruta.is_file():
        with resumen_ruta.open('r', newline='', encoding='utf-8-sig') as f:
            for fila in csv.DictReader(f):
                clave = (fila.get('particion'), fila.get('actor'))
                if clave not in pares_procesados:
                    resumen_conservado[clave] = fila

    with manifest_ruta.open('w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        for fila in filas_conservadas:
            escritor.writerow({campo: fila.get(campo, '') for campo in campos})
        f.flush()
        for particion, actor, imagenes in trabajos:
            destino = args.salida / particion / actor
            destino.mkdir(parents=True, exist_ok=True)
            filas, motivos = procesar_actor(particion, actor, imagenes, destino, detector, cv2, np, args)
            for fila in filas:
                escritor.writerow(fila)
            f.flush()
            resumen_conservado[(particion, actor)] = {
                'particion': particion,
                'actor': actor,
                'total_origen': motivos.get('total_origen', 0),
                'guardados': motivos.get('guardados', 0),
                'sin_rostro': motivos.get('sin_rostro', 0),
                'varios_rostros': motivos.get('varios_rostros', 0),
                'rostro_pequeno': motivos.get('rostro_pequeno', 0),
                'no_leida': motivos.get('no_leida', 0),
                'recorte_vacio': motivos.get('recorte_vacio', 0),
            }
            print(f'{particion}/{actor}: {motivos}')

    with resumen_ruta.open('w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.DictWriter(f, fieldnames=resumen_campos)
        escritor.writeheader()
        for clave in sorted(resumen_conservado):
            fila = resumen_conservado[clave]
            escritor.writerow({campo: fila.get(campo, 0) for campo in resumen_campos})

    print(f'Terminado. Recortes guardados en: {args.salida}')
    print('Revisa visualmente los recortes antes de calibrar/evaluar el umbral de Desconocido.')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
