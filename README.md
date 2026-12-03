# Sistema de Reconocimiento de Personas en Video en Vivo con Transfer Learning

Aplicación de visión por computadora en tiempo real que detecta múltiples rostros desde la cámara web, identifica a las **6 personas registradas (`P01`–`P06`)** mediante una CNN preentrenada ajustada por *fine-tuning* y etiqueta como **«Desconocido»** a cualquier rostro cuya confianza esté por debajo del umbral calibrado.

La aplicación soporta **dos modelos entrenados** documentados en sus respectivos notebooks, con el **Modelo V2 (`FaceNet — VGGFace2`)** configurado por defecto por ser la versión funcional y recomendada tras el proceso iterativo de mejora.

**Asignatura:** Análisis, Procesamiento y Aplicación de Inteligencia Artificial  
**Curso:** Séptimo A — Sistemas de Información, PUCE Sede Ambato  
**Docente:** Ing. Alex Mora Parra, Mgtr.

## Integrantes
- Johan López
- Damian Iza

---

## Arquitectura del Sistema (4 Etapas)

1. **Captura (`scr/app.py`):** Lectura continua de fotogramas de la cámara web con OpenCV.
2. **Detección y recorte de rostros (`scr/detector.py`):** Localización de múltiples rostros simultáneos por fotograma usando **OpenCV YuNet** (`face_detection_yunet_2026may.onnx`) y recorte con un **margen del 15 % por lado sin deformar**, replicando exactamente el proceso de extracción del dataset (`scripts/extraccion_rostros/capturar_rostros.py`).
3. **Reconocimiento (`scr/reconocedor.py`):** Carga automática de los metadatos del `.pt` (`arch`, `img_size`, `mean`, `std`, `classes`, `threshold`), preprocesamiento determinista idéntico al entrenamiento, inferencia por lotes (*batch*) con el modelo seleccionado (`FaceNet` o `MobileNetV3-Large`) y decisión de rechazo (**«Desconocido»**) cuando `confianza < umbral`.
4. **Visualización y fluidez (`scr/app.py`):** Rastreo ligero por IoU con suavizado temporal de probabilidades (promedio de los últimos 5 cuadros para evitar parpadeo), inferencia configurable cada N cuadros (`cada_n_cuadros = 2`) y visualización en vivo de cajas, identidad, confianza y **FPS reales** (35–44 FPS en CPU).

---

## Modelos Utilizados y Resultados Principales

El repositorio incluye el desarrollo de dos versiones para evidenciar el diagnóstico y solución del sobreajuste inter-sesión:

### 1. Modelo Principal (Recomendado y Funcional): V2 — `FaceNet` (`InceptionResnetV1 — VGGFace2`)
- **Notebook:** [notebooks/entrenamiento_VF.ipynb](notebooks/entrenamiento_VF.ipynb) | **Archivo:** `modelo_reconocimientov2.pt` *(activo por defecto en `config.json`)*.
- **Arquitectura:** `InceptionResnetV1` preentrenado en **`VGGFace2`** (~3.31 M de rostros, 23,485,702 parámetros totales), entrada `160 × 160`, normalización `[-1, 1]`, `label_smoothing = 0.1`, `dropout = 0.4`.
- **Dataset:** `train = 346` (ampliando `P02` de 44 a 65 imágenes), `validation = 359`, `test = 391`, `desconocidos_calibracion = 79`, `desconocidos_prueba = 77`.
- **Resultados Laboratorio A/B (validación, GPU Tesla T4):**
  - `E1_feat_ext` (*feature extraction*, 3,078 params): `val_acc = 99.72 %`, `val_f1_macro = 0.9973` *(mejor global por 1 imagen)*.
  - **`E4_lr_1e5`** (*fine-tuning* parcial `block8 + last_linear + logits`, `lr_backbone = 1e-5`): **`val_acc = 99.44 %`**, **`val_f1_macro = 0.9945`** → **Configuración final seleccionada con *fine-tuning***.
  - `E0_base` (*partial*, `lr_backbone = 1e-4`): `val_acc = 99.44 %`, `val_f1_macro = 0.9943`.
  - `E3_no_aug` (*partial*, sin aumentos): `val_acc = 99.44 %`, `val_f1_macro = 0.9943`.
  - `E2_full` (*fine-tuning* completo): `val_acc = 99.16 %`, `val_f1_macro = 0.9914`.
- **Evaluación final en `test` (Sesión C, `n = 391`) y `desconocidos_prueba` (`n = 77`):**
  - **Exactitud cerrada:** **`99.23 %`** | **F1 Macro:** **`0.9922`** (solo 3 errores en 391 imágenes).
  - **Umbral calibrado:** **`0.65`**.
  - **Aceptación errónea de desconocidos:** **`6.49 %`** (**93.51 %** de rechazo correcto).
  - **Errores de identidad entre registrados aceptados:** **`0.00 %`**.
  - **Rechazo de registrados:** `22.76 %` (`77.24 %` correctamente identificados y aceptados).
  - **Rendimiento verificado en vivo (CPU):** **35–44 FPS**, reconocimiento multi-rostro y rechazo efectivo de desconocidos.

### 2. Modelo Inicial (Referencia / Comparativa): V1 — `MobileNetV3-Large` (`ImageNet-1K`)
- **Notebook:** [notebooks/entrenamientov1.ipynb](notebooks/entrenamientov1.ipynb) | **Archivo:** `modelo_reconocimiento.pt`.
- **Resultados:** Mejor variante `E2_full` (`val_acc = 61.28 %`, `val_f1_macro = 0.5643`), cayendo a **`30.95 %`** (`F1 = 0.2558`) en `test` con `umbral = 0.30` (`100 %` aceptación de desconocidos) debido a sobreajuste severo a accesorios/fondo de la Sesión A (como el intercambio de una gorra amarilla entre `P06` y `P02`). Su diagnóstico motivó la migración al Modelo V2.

---

## Estructura del Repositorio

```text
reconocimiento-personas/
├── README.md
├── requirements.txt
├── config.json              # Parámetros configurables (por defecto apunta a modelo_reconocimientov2.pt)
├── .gitignore               # Excluye dataset/, videos/, consentimientos/, Documentacion/ y *.pt
├── notebooks/
│   ├── entrenamientov2.ipynb  # Notebook principal (FaceNet — VGGFace2)
│   └── entrenamientov1.ipynb  # Primera iteración (MobileNetV3-Large)
├── scr/
│   ├── detector.py          # Detección y recorte de rostros (YuNet + margen 15 %)
│   ├── reconocedor.py       # Carga automática de .pt (FaceNet o MobileNetV3), preprocesamiento y umbral
│   └── app.py               # Captura de video, suavizado temporal, visualización y FPS
└── scripts/
    └── extraccion_rostros/
        ├── capturar_rostros.py
        ├── capturar_rostros_desconocidos.py
        └── face_detection_yunet_2026may.onnx
```

---

## Instalación y Ejecución Paso a Paso

### 1. Clonar el repositorio y crear el entorno virtual
```bash
git clone <URL_DEL_REPOSITORIO>
cd reconocimiento-personas
python -m venv .venv
```

Activar el entorno virtual:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

### 2. Instalar dependencias (soporte para ambos modelos)
```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps facenet-pytorch==2.6.0
```
> **Nota:** `requests` y `tqdm` (requeridas por `facenet-pytorch` en tiempo de ejecución) ya están incluidas en `requirements.txt`. Se instala `facenet-pytorch` con `--no-deps` para evitar que sus límites de versión antiguos degraden `torch` o `Pillow`.

### 3. Descargar los modelos entrenados (`.pt`)
Por motivos de privacidad y tamaño, los archivos `.pt` **no se suben a GitHub**.
1. Descarga los modelos_reconocimientov2.pt y modelo_reconocimiento.pt desde la carpeta compartida de Google Drive: https://drive.google.com/drive/folders/1TxGn2UqdaTDATxEyNOo-qPH-qMWD_wcj?usp=sharing
2. Colócalos en la **raíz del proyecto**:
   - `reconocimiento-personas/modelo_reconocimientov2.pt` *(Modelo V2 — FaceNet, recomendado)*.
   - `reconocimiento-personas/modelo_reconocimiento.pt` *(Modelo V1 — MobileNetV3, opcional para comparación)*.

### 4. Ejecutar la aplicación en vivo

#### Opción 1 — Ejecutar el Modelo V2 (FaceNet, recomendado y por defecto)
```bash
python scr/app.py
```
*(Equivalente a `python scr/app.py --modelo modelo_reconocimientov2.pt`)*

#### Opción 2 — Probar el Modelo V1 (MobileNetV3-Large, comparativa inicial)
```bash
python scr/app.py --modelo modelo_reconocimiento.pt
```

#### Parámetros configurables (CLI o `config.json`)
Puedes editar `config.json` (incluyendo `ruta_modelo`, `umbral`, `camara` y `nombres_personas`) o sobrescribirlos por línea de comandos:
```bash
python scr/app.py --modelo modelo_reconocimientov2.pt --camara 0 --umbral 0.65 --cada-n-cuadros 2 --suavizado 5
```
- **Controles en pantalla:** `Q` o `ESC` para salir; teclas `+` / `-` para subir o bajar el umbral en vivo en pasos de `0.05`.

---

## Video Demostrativo
- Enlace al video (8–12 min): *(colocar enlace de YouTube «no listado» o Google Drive)*

---

## Limitaciones Conocidas
- **Reutilización de `validation`:** Se usó `validation` tanto para seleccionar hiperparámetros como para calibrar el umbral; aunque `test` se evaluó una sola vez, disponer de una partición dedicada de calibración daría mayor independencia estadística.
- **Rechazos conservadores en poses extremas (V2):** Con `umbral = 0.65` y `label_smoothing = 0.1`, las poses muy inclinadas u oclusiones fuertes pueden etiquetarse como «Desconocido» (`22.76 %` en `test`, a cambio de `0.00 %` errores de identidad aceptados). En vivo el umbral puede ajustarse dinámicamente con `+`/`-`.
- **Diferencia de dominio en desconocidos:** `desconocidos_prueba` proviene de fotografías de estudio/cine, distintas en nitidez e iluminación a la webcam; por ello se validó también el rechazo en vivo con personas reales frente a cámara.

## Nota de Privacidad y Uso Académico
Las imágenes del dataset corresponden a datos biométricos sensibles según la **Ley Orgánica de Protección de Datos Personales del Ecuador (LOPDP)**. Todas las personas registradas firmaron un consentimiento informado de uso exclusivamente académico con eliminación al cierre del periodo. Ni las imágenes del dataset, ni los videos, ni los consentimientos, ni los modelos entrenados (`.pt`) se publican en este repositorio (excluidos mediante `.gitignore`).
