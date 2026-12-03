"""Extrae rostros de Pxx/sesionA,B,C sin mezclar sesiones. Python >=3.10."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import re
import sys

EXTENSIONES = {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm'}
PARTICIONES = {'A': 'train', 'B': 'validation', 'C': 'test'}
ORDEN_PARTICIONES = ('train', 'validation', 'test')
CARPETA_SCRIPT = Path(__file__).resolve().parent
RAIZ_PROYECTO = CARPETA_SCRIPT.parents[1]
ENTRADA_DEFECTO = RAIZ_PROYECTO / 'videos'
SALIDA_DEFECTO = RAIZ_PROYECTO / 'dataset'
MODELO_DEFECTO = CARPETA_SCRIPT / 'face_detection_yunet_2026may.onnx'


def descubrir(raiz):
    """Acepta P01/sesionA.mp4 o P01/sesionA/cualquier_video.mp4."""
    trabajos = []
    for persona in sorted(raiz.iterdir()):
        if not persona.is_dir() or not re.fullmatch(r'P\d+', persona.name, re.I):
            continue
        for entrada in sorted(persona.iterdir()):
            nombre = entrada.name if entrada.is_dir() else entrada.stem
            match = re.fullmatch(r'sesion[ _-]?([ABC])', nombre, re.I)
            if not match:
                continue
            sesion = match[1].upper()
            videos = sorted(p for p in entrada.rglob('*') if p.suffix.lower() in EXTENSIONES) if entrada.is_dir() else [entrada]
            for video in videos:
                if video.is_file() and video.suffix.lower() in EXTENSIONES:
                    trabajos.append((persona.name.upper(), sesion, video))
    return trabajos


def recortar_rostro(frame, caja, margen=0.15):
    """Reutilizar esta misma función en la app. Margen por lado, sin deformar."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = map(float, caja[:4])
    x1 = max(0, math.floor(x - margen * w))
    y1 = max(0, math.floor(y - margen * h))
    x2 = min(w_img, math.ceil(x + w * (1 + margen)))
    y2 = min(h_img, math.ceil(y + h * (1 + margen)))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def sha256(ruta):
    digest = hashlib.sha256()
    with ruta.open('rb') as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
            digest.update(bloque)
    return digest.hexdigest()


def procesar(video, destino, detector, cv2, args, prefijo):
    captura = cv2.VideoCapture(str(video))
    if not captura.isOpened():
        captura.release()
        raise RuntimeError(f'No se pudo abrir el video: {video}')
    filas, motivos = [], Counter()
    try:
        fps = captura.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f'FPS inválidos en {video}; conviértelo a MP4 con FPS constantes.')
        paso = max(1, round(fps * args.intervalo))
        indice = 0
        while True:
            ok, frame = captura.read()
            if not ok:
                break
            actual = indice
            indice += 1
            if actual % paso:
                continue
            motivos['muestreados'] += 1
            alto, ancho = frame.shape[:2]
            escala = min(1.0, args.max_lado / max(alto, ancho))
            pequeno = cv2.resize(frame, (max(1, round(ancho * escala)), max(1, round(alto * escala)))) if escala < 1 else frame
            ph, pw = pequeno.shape[:2]
            detector.setInputSize((pw, ph))
            _, caras = detector.detect(pequeno)
            if caras is None or len(caras) == 0:
                motivos['sin_rostro'] += 1
                continue
            # No elegimos la cara mayor: podría asignar una identidad equivocada.
            if len(caras) != 1:
                motivos['varios_rostros'] += 1
                continue
            cara = caras[0]
            caja = [float(cara[0]) * ancho / pw, float(cara[1]) * alto / ph,
                    float(cara[2]) * ancho / pw, float(cara[3]) * alto / ph]
            if min(caja[2:]) < args.min_rostro:
                motivos['rostro_pequeno'] += 1
                continue
            recorte, limites = recortar_rostro(frame, caja, args.margen)
            if recorte.size == 0:
                motivos['recorte_vacio'] += 1
                continue
            # Guardar el recorte original: RGB, resize y Normalize van en el notebook/app.
            nombre = f'{prefijo}_f{actual:08d}.jpg'
            archivo = destino / nombre
            if not cv2.imwrite(str(archivo), recorte, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f'No se pudo guardar {archivo}')
            filas.append({'imagen': archivo.relative_to(args.salida).as_posix(),
                          'video': video.relative_to(args.entrada).as_posix(),
                          'frame': actual, 'segundos_aprox': round(actual / fps, 4),
                          'confianza_detector': round(float(cara[-1]), 5),
                          'caja_recorte': json.dumps(limites)})
            motivos['guardados'] += 1
        if indice == 0:
            raise RuntimeError(f'No se decodificaron cuadros en {video}')
    finally:
        captura.release()
    return filas, dict(motivos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entrada', type=Path, default=ENTRADA_DEFECTO,
                        help=f'Carpeta que contiene P01, P02, etc. (por defecto: {ENTRADA_DEFECTO})')
    parser.add_argument('--salida', type=Path, default=SALIDA_DEFECTO,
                        help=f'Carpeta destino con train/validation/test (por defecto: {SALIDA_DEFECTO})')
    parser.add_argument('--modelo', type=Path, default=MODELO_DEFECTO,
                        help=f'Ruta al detector YuNet ONNX (por defecto: {MODELO_DEFECTO.name})')
    parser.add_argument('--intervalo', type=float, default=0.5, help='Segundos entre cuadros, por defecto 0.5')
    parser.add_argument('--margen', type=float, default=0.15, help='Margen por lado respecto a la caja')
    parser.add_argument('--confianza', type=float, default=0.9, help='Umbral del detector; no es el umbral de Desconocido')
    parser.add_argument('--min-rostro', type=int, default=80, help='Lado mínimo de la caja original en píxeles')
    parser.add_argument('--max-lado', type=int, default=640, help='Máximo lado para detectar; se recorta el original')
    parser.add_argument('--personas', nargs='+',
                        help='Procesa solo las personas indicadas (ej. --personas P03 o --personas P03 P04)')
    parser.add_argument('--solo-nuevos', action='store_true',
                        help='Omite carpetas particion/Pxx que ya tienen archivos y extrae solo las nuevas')
    parser.add_argument('--sobrescribir', action='store_true',
                        help='Elimina los recortes .jpg previos en las carpetas destino antes de extraer')
    parser.add_argument('--listar', action='store_true', help='Solo muestra los videos y su partición')
    args = parser.parse_args()
    if args.solo_nuevos and args.sobrescribir:
        parser.error('No uses --solo-nuevos y --sobrescribir al mismo tiempo.')
    if not args.entrada.is_dir():
        parser.error('La carpeta de entrada no existe.')
    if not (math.isfinite(args.intervalo) and args.intervalo > 0 and math.isfinite(args.margen)
            and 0 <= args.margen <= 1 and 0 < args.confianza <= 1
            and args.min_rostro > 0 and args.max_lado > 0):
        parser.error('Revisa intervalo, margen, confianza y tamaños.')
    trabajos_todos = descubrir(args.entrada)
    if not trabajos_todos:
        parser.error('No se encontraron videos. Usa P01/sesionA.mp4 o P01/sesionA/video.mp4.')
    trabajos = trabajos_todos
    if args.personas:
        filtro_personas = {p.upper() for p in args.personas}
        trabajos = [t for t in trabajos_todos if t[0] in filtro_personas]
        if not trabajos:
            parser.error(f'No se encontraron videos para: {sorted(filtro_personas)}')
    if args.solo_nuevos:
        pendientes, omitidos = [], []
        for item in trabajos:
            persona, sesion, _ = item
            destino = args.salida / PARTICIONES[sesion] / persona
            if destino.exists() and any(destino.iterdir()):
                omitidos.append((persona, PARTICIONES[sesion]))
            else:
                pendientes.append(item)
        for persona, particion in sorted(set(omitidos)):
            print(f'OMITIDO (ya tiene archivos): {particion}/{persona}')
        trabajos = pendientes
        if not trabajos:
            print('No hay carpetas nuevas por procesar. Todas las sesiones encontradas ya tienen archivos.')
            return
    for persona, sesion, video in trabajos:
        print(f'{persona} | sesión {sesion} -> {PARTICIONES[sesion]} | {video}')
    for persona in sorted({p for p, _, _ in trabajos}):
        faltantes = set(PARTICIONES) - {s for p, s, _ in trabajos_todos if p == persona}
        if faltantes:
            print(f'AVISO: {persona} no tiene sesiones: {sorted(faltantes)}')
    if args.listar:
        return
    if not args.modelo or not args.modelo.is_file():
        parser.error('Indica --modelo con el archivo YuNet .onnx descargado.')
    # Evitar que una copia del mismo video pase a distintas particiones o personas.
    vistos = {}
    for persona, sesion, video in trabajos_todos:
        digest = sha256(video)
        if digest in vistos:
            parser.error(f'Video duplicado byte a byte: {video} y {vistos[digest]}. Revisa la separación.')
        vistos[digest] = str(video)
    destinos_objetivo = sorted({args.salida / PARTICIONES[sesion] / persona for persona, sesion, _ in trabajos})
    con_archivos = [d for d in destinos_objetivo if d.exists() and any(d.iterdir())]
    if con_archivos and not args.sobrescribir:
        listado = ', '.join(str(d) for d in con_archivos[:5])
        parser.error(
            f'Ya existen archivos en carpetas destino ({listado}). '
            'Usa --solo-nuevos para omitirlas o --sobrescribir para reemplazar los recortes previos.'
        )
    import cv2
    detector = cv2.FaceDetectorYN.create(str(args.modelo), '', (320, 320), args.confianza, 0.3, 5000)
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.sobrescribir:
        for destino in con_archivos:
            for previo in destino.glob('*.jpg'):
                previo.unlink()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(particiones=PARTICIONES, opencv_version=cv2.__version__, modelo_sha256=sha256(args.modelo))
    (args.salida / 'config_extraccion.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    pares_procesados = {(persona, PARTICIONES[sesion]) for persona, sesion, _ in trabajos}
    campos = ['persona', 'particion', 'sesion', 'imagen', 'video', 'frame', 'segundos_aprox', 'confianza_detector', 'caja_recorte']
    manifest_ruta = args.salida / 'manifest.csv'
    filas_conservadas = []
    if manifest_ruta.is_file():
        with manifest_ruta.open('r', newline='', encoding='utf-8-sig') as f:
            for fila in csv.DictReader(f):
                if (fila.get('persona'), fila.get('particion')) not in pares_procesados:
                    filas_conservadas.append(fila)
    conteos = Counter((fila['persona'], fila['particion']) for fila in filas_conservadas)
    indice_video = Counter()
    with manifest_ruta.open('w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        for fila in filas_conservadas:
            escritor.writerow({campo: fila.get(campo, '') for campo in campos})
        f.flush()
        for persona, sesion, video in trabajos:
            particion = PARTICIONES[sesion]
            destino = args.salida / particion / persona
            destino.mkdir(parents=True, exist_ok=True)
            numero = indice_video[(persona, sesion)]
            indice_video[(persona, sesion)] += 1
            filas, motivos = procesar(video, destino, detector, cv2, args, f'{persona}_{sesion}_v{numero:03d}')
            for fila in filas:
                escritor.writerow(dict(persona=persona, particion=particion, sesion=sesion, **fila))
            f.flush()
            conteos[(persona, particion)] += len(filas)
            print(f'{video.name}: {motivos}')
    personas_resumen = sorted({p for p, _ in conteos} | {p for p, _, _ in trabajos})
    with (args.salida / 'resumen.csv').open('w', newline='', encoding='utf-8-sig') as f:
        escritor = csv.writer(f)
        escritor.writerow(['persona', *ORDEN_PARTICIONES, 'total'])
        for persona in personas_resumen:
            cantidades = [conteos[(persona, part)] for part in ORDEN_PARTICIONES]
            escritor.writerow([persona, *cantidades, sum(cantidades)])
            print(persona, dict(zip(ORDEN_PARTICIONES, cantidades)), 'total:', sum(cantidades))
            if sum(cantidades) < 80 or not all(cantidades):
                print('AVISO: faltan imágenes o alguna partición está vacía. Revisa antes de entrenar.')
    print('Terminado. Revisa visualmente los recortes antes de entrenar. No se verifica identidad automáticamente.')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}. Si la extracción empezó, conserva sus registros y usa otra salida al repetir.', file=sys.stderr)
        sys.exit(1)
