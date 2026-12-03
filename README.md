# Sistema de Reconocimiento de Personas en Video en Vivo con Transfer Learning

Aplicación de visión por computadora en tiempo real que detecta múltiples rostros desde la cámara web, identifica a las **6 personas registradas (`P01`–`P06`)** mediante una CNN ajustada por *fine-tuning* (`MobileNetV3-Large`) y etiqueta como **«Desconocido»** a cualquier rostro cuya confianza esté por debajo del umbral configurado.

**Asignatura:** Análisis, Procesamiento y Aplicación de Inteligencia Artificial  
**Curso:** Séptimo A — Sistemas de Información, PUCE Sede Ambato  
**Docente:** Ing. Alex Mora Parra, Mgtr.

## Integrantes
- Johan López
- Damian Iza
---

## Arquitectura del Sistema (4 Etapas)

1. **Captura (`scr/app.py`):** Lectura continua de fotogramas de la cámara web con OpenCV.
2. **Detección y recorte de rostros (`scr/detector.py`):** Localización de múltiples rostros por fotograma usando **OpenCV YuNet** (`face_detection_yunet_2026may.onnx`) y recorte con un **margen del 15 % por lado sin deformar**, replicando exactamente el proceso de extracción del dataset (`scripts/extraccion_rostros/capturar_rostros.py`).
3. **Reconocimiento (`scr/reconocedor.py`):** Preprocesamiento determinista idéntico al entrenamiento (`RGB`, `Resize(224×224)`, `ToTensor`, normalización ImageNet), inferencia por lotes (*batch*) con **MobileNetV3-Large** ajustada por *fine-tuning* y decisión de rechazo (**«Desconocido»**) según el umbral de confianza.
4. **Visualización y fluidez (`scr/app.py`):** Rastreo ligero por IoU con suavizado temporal de probabilidades (promedio de los últimos cuadros para evitar parpadeo), inferencia configurable cada N cuadros y visualización en vivo de cajas, identidad, confianza y **FPS reales**.

---

## Modelo Utilizado y Resultados Principales

- **Arquitectura:** `MobileNetV3-Large` (`IMAGENET1K_V2`, 4,209,718 parámetros totales) adaptada a 6 clases (`P01`–`P06`).
- **Laboratorio de experimentos A/B (validación, `n = 359`):**
  - `E2_full` (*fine-tuning* completo, `lr_head=1e-3`, `lr_backbone=1e-4`, con aumentos): **`val_acc = 61.28 %`**, **`val_f1_macro = 0.5643`**, `val_loss = 1.2369` → **Configuración seleccionada**.
  - `E4_lr_1e5` (*partial*, `lr_backbone=1e-5`): `val_acc = 56.55 %`, `val_f1_macro = 0.5028`.
  - `E1_feat_ext` (extracción de características): `val_acc = 55.99 %`, `val_f1_macro = 0.4986`.
  - `E0_base` (*partial*, `lr_backbone=1e-4`): `val_acc = 55.99 %`, `val_f1_macro = 0.4976`.
  - `E3_no_aug` (*partial*, sin aumentos): `val_acc = 52.09 %`, `val_f1_macro = 0.4489`.
- **Evaluación final en `test` (Sesión C, `n = 391`):** Exactitud cerrada `30.95 %`, `F1 macro = 0.2558` (detalle completo, matriz de confusión, calibración de umbral y mapas Grad-CAM en [notebooks/entrenamiento.ipynb](notebooks/entrenamiento.ipynb)).

---

## Estructura del Repositorio

```text
reconocimiento-personas/
├── README.md
├── requirements.txt
├── config.json
├── .gitignore
├── notebooks/
│   └── entrenamiento.ipynb
├── scr/
│   ├── detector.py          # Detección y recorte de rostros (YuNet + margen 15 %)
│   ├── reconocedor.py       # Carga del .pt, preprocesamiento e inferencia con umbral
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

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Descargar el modelo entrenado (`.pt`)
Por motivos de privacidad y tamaño, el archivo `modelo_reconocimiento.pt` **no se incluye en GitHub**.
1. Descarga `modelo_reconocimiento.pt` desde la carpeta compartida de Google Drive: https://drive.google.com/drive/folders/1TxGn2UqdaTDATxEyNOo-qPH-qMWD_wcj?usp=sharing
2. Coloca el archivo en la **raíz del proyecto**: `reconocimiento-personas/modelo_reconocimiento.pt` (o indica su ruta en `config.json` / `--modelo`).

### 4. Ejecutar la aplicación en vivo
```bash
python scr/app.py
```

#### Parámetros configurables (CLI o `config.json`)
Puedes editar `config.json` (incluyendo los nombres visibles en `nombres_personas`) o sobrescribir opciones por línea de comandos:
```bash
python scr/app.py --camara 0 --umbral 0.70 --cada-n-cuadros 2 --suavizado 5
```
- **Controles en pantalla:** `Q` o `ESC` para salir; teclas `+` / `-` para subir o bajar el umbral en vivo en pasos de `0.05`.

---

## Video Demostrativo
- Enlace al video (8–12 min): *(colocar enlace de YouTube «no listado» o Google Drive)*

---

## Limitaciones Conocidas
- **Sobreajuste al dominio de la Sesión A:** Los 5 experimentos alcanzaron `100 %` en entrenamiento (`train = 333` imágenes de una sola sesión por persona), produciendo una caída de desempeño ante cambios fuertes de iluminación, accesorios (como gafas oscuras) o fondo en la Sesión C.
- **Sobreconfianza del *softmax*:** La confianza *softmax* cruda tiende a ser alta incluso frente a desconocidos; en vivo puede ajustarse el umbral con `--umbral` o teclas `+`/`-`, y como mejora futura se recomienda usar *label smoothing*, calibración de temperatura o *embeddings* faciales con similitud coseno.
- **Dependencia del hardware local:** Los FPS dependen del procesador/GPU del equipo donde se ejecute la cámara web; el parámetro `--cada-n-cuadros` permite equilibrar fluidez y frecuencia de actualización.

## Nota de Privacidad y Uso Académico
Las imágenes del dataset corresponden a datos biométricos sensibles (Ley Orgánica de Protección de Datos Personales del Ecuador). Todas las personas registradas firmaron un consentimiento informado de uso exclusivamente académico con eliminación al cierre del periodo. Ni las imágenes del dataset, ni los videos, ni los consentimientos, ni el modelo entrenado (`.pt`) se publican en este repositorio (excluidos mediante `.gitignore`).
