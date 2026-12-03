# Extracción de rostros por sesión

Requiere Python 3.10–3.12. Ejecuta los comandos desde la carpeta del script.

## 1. Instalar

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Descargar el detector

Descarga `face_detection_yunet_2023mar.onnx` desde:
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

En GitHub abre el archivo y usa Download raw file (no guardes la página HTML).
Colócalo junto al script. Es el detector preentrenado; aún no es el modelo que entrenarás para reconocer identidades.

## 3. Entrada

La carpeta raíz puede tener cualquier nombre, por ejemplo `videos`. Dentro:

```text
videos/
  P01/
    sesionA/video.mp4
    sesionB/video.mp4
    sesionC/video.mp4
  P02/
    sesionA.mp4
    sesionB.mp4
    sesionC.mp4
```

Acepta ambos formatos, varios videos por carpeta de sesión y extensiones MP4, MOV, AVI, MKV, M4V y WEBM. No acepta imágenes como entrada. Los nombres de sesión pueden ser sesionA, sesion_A o sesion-A, sin importar mayúsculas. Solo busca personas P seguidas de números. Cada video debe mostrar únicamente al participante de su carpeta. Las sesiones deben ser grabaciones independientes, no fragmentos de una misma toma repartidos entre particiones.

## 4. Revisar antes de extraer

Por defecto el script usa `videos/` como entrada, `dataset/` como salida y `face_detection_yunet_2026may.onnx` como modelo:

```powershell
.\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros.py --listar
```

A va a `train`; B a `validation`; C a `test`. Este comando no modifica los videos ni crea archivos. Revisa que haya tres sesiones por persona.

## 5. Extraer

```powershell
.\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros.py --intervalo 0.5
```

Las imágenes se guardan en `dataset/train/<Pxx>/`, `dataset/validation/<Pxx>/` y `dataset/test/<Pxx>/`. No modifica ni mueve los videos originales.

- **Agregar nuevas personas o sesiones después** (sin tocar ni perder lo ya extraído):
  ```powershell
  .\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros.py --solo-nuevos
  ```
- **Extraer solo personas específicas** (por ejemplo `P03`):
  ```powershell
  .\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros.py --personas P03
  ```
- **Reemplazar recortes previos** de las personas procesadas: agrega `--sobrescribir` (puede combinarse con `--personas P03` para rehacer solo esa persona).

En todos los casos se conservan en `manifest.csv` y `resumen.csv` los registros de las personas que no se volvieron a procesar. También puedes cambiar las rutas con `--entrada`, `--salida` y `--modelo`.

## 6. Resultado

- `dataset/train/P01/`, `dataset/validation/P01/`, `dataset/test/P01/`, etc.: recortes JPG a resolución original.
- `dataset/manifest.csv`: persona, sesión, partición, video, cuadro, tiempo aproximado, caja y confianza del detector.
- `dataset/resumen.csv`: cantidades por persona y partición.
- `dataset/config_extraccion.json`: parámetros, versión de OpenCV y huella del detector para reproducibilidad.

El resumen refleja la extracción ANTES de tu revisión manual. Recalcula cantidades si eliminas imágenes y conserva el manifest como registro de origen.

## 7. Desconocidos (imágenes de actores)

Para recortar las fotos de `dataset/desconocidos_calibracion/` y `dataset/desconocidos_prueba/` con el mismo detector YuNet y margen del 15 %:

```powershell
.\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros_desconocidos.py --listar
.\.venv\Scripts\python.exe scripts\extraccion_rostros\capturar_rostros_desconocidos.py
```

Guarda los recortes en `dataset/desconocidos_recortados/` conservando `desconocidos_calibracion/<actor>/` y `desconocidos_prueba/<actor>/` (puedes cambiar la carpeta con `--salida`, y usar `--solo-nuevos` o `--sobrescribir`).

## Criterios

Por defecto se evalúa un cuadro cada 0.5 s. Se ignoran cuadros sin cara, con varias caras o con una caja menor de 80 píxeles de lado. La detección se realiza con lado máximo de 640 píxeles y el recorte se toma del original. El margen es 15% de ancho/alto por lado, limitado a los bordes del cuadro. La confianza 0.9 es del detector: NO es el umbral de identidad/Desconocido.

No hay filtro automático de borrosidad ni de duplicados visuales: revisa los recortes manualmente. Sí se bloquean videos idénticos byte a byte, incluso con nombres distintos. Eso no detecta videos recodificados ni fragmentos de una misma toma.

Con 30 segundos y un intervalo de 0.5 s obtendrás aproximadamente 60 candidatos antes de descartes. Para acercarte a 90 imágenes de entrenamiento necesitarás más duración o varios videos de la sesión A. No reduzcas el intervalo solo para generar fotos casi iguales. Si faltan imágenes, prioriza nuevas capturas variadas. El script no impone un máximo ni garantiza cantidades.

Para ajustar el detector puedes cambiar `--confianza`, `--min-rostro`, `--max-lado` y `--margen`. Si cambias margen o detector, aplica la misma regla posteriormente en la app. La función `recortar_rostro` está separada para reutilizarla. Los recortes se guardan sin resize ni normalización: entrenamiento y app aplicarán el mismo pipeline determinista de evaluación, convirtiendo BGR a RGB cuando corresponda. Los aumentos aleatorios pertenecen solo al entrenamiento.

No se comprueba la identidad de quien aparece: la etiqueta proviene del nombre de carpeta. Revisa que los rostros correspondan a la persona. Este script procesa las personas registradas; los desconocidos deben prepararse aparte, sin incorporarlos como una clase en train.

No publiques videos, recortes ni manifiestos personales en GitHub. Excluye esas carpetas en .gitignore.

Referencia técnica: https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html
