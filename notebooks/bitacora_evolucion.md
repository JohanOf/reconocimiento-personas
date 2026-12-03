# Bitácora Técnica de Evolución del Modelo: de Notebook 1 (`MobileNetV3-Large`) a Notebook 2 (`FaceNet — VGGFace2`)

**Proyecto:** Sistema de Reconocimiento de Personas en Video en Vivo con Transfer Learning  
**Asignatura:** Análisis, Procesamiento y Aplicación de Inteligencia Artificial — PUCE Sede Ambato  
**Objetivo de esta bitácora:** Documentar de forma transparente el ciclo iterativo de diagnóstico y mejora del proyecto: qué ocurrió en la primera versión (`entrenamientov1.ipynb`), cómo las pruebas en vivo y la auditoría de imágenes revelaron la causa raíz del fallo, y cómo las correcciones aplicadas en la segunda versión (`entrenamientov2.ipynb`) resolvieron el problema.

---

## 1. Resumen del Notebook 1 (`entrenamientov1.ipynb` — `MobileNetV3-Large`)

### Configuración inicial
- **Arquitectura:** `MobileNetV3-Large` (`IMAGENET1K_V2`, 4,209,718 parámetros totales), entrada `224 × 224`, normalización ImageNet.
- **Dataset inicial:** `train = 333` (`P01=78, P02=44, P03=60, P04=63, P05=38, P06=50`), `validation = 359`, `test = 391`, `desconocidos_calibracion = 79`, `desconocidos_prueba = 77`.
- **Entrenamiento:** `AdamW`, `OneCycleLR`, `batch_size = 16`, `label_smoothing = 0.0`, ejecutado en **CPU** (tiempos entre 264 s y 1,057 s por experimento).

### Resultados del Laboratorio A/B (Validación) y Prueba (`test`)
- Los **cinco experimentos** memorizaron `train` (`train_acc = 100 %` entre las épocas 5 y 7, `tr_loss ≈ 0.001–0.005`), pero quedaron estancados entre **`52.09 %` y `61.28 %`** en `validation` (brecha de ~40 pp y aumento progresivo de `val_loss`).
- La mejor opción en validación fue **`E2_full`** (`val_acc = 61.28 %`, `val_f1_macro = 0.5643`, `val_loss = 1.2369`).
- Al evaluar en **`test` (Sesión C)**, el desempeño colapsó a **`30.95 %` de exactitud cerrada (`F1 macro = 0.2558`)**:
  - **`P02` obtuvo `0.00 %` (0/55):** 53 de 55 imágenes (`96 %`) fueron clasificadas como **`P06`**.
  - **`P06` obtuvo `0.00 %` (0/52):** 30 de 52 imágenes (`58 %`) se confundieron con `P05`.
  - **`P04` obtuvo `12.50 %` (7/56):** 33 de 56 (`59 %`) se confundieron con `P01`.
- **Grad-CAM (V1):** En los aciertos de `P01` el modelo se concentró en las **gafas oscuras deportivas**, y en los errores abandonó el rostro para fijarse en el **borde superior del cabello y el fondo**.

---

## 2. Evidencia de las Pruebas en Vivo (Detonante del Cambio)

Al integrar el primer modelo (`modelo_reconocimiento.pt`) en la aplicación local (`scr/app.py`), las pruebas en vivo fueron decisivas: confirmaron que la **ingeniería de la aplicación funcionaba con fluidez (31–44 FPS en CPU y detección multi-rostro)**, pero dejaron al descubierto dos fallos críticos del modelo: **confianzas infladas (89 %–99 %)** con identidades erróneas y **ausencia total de rechazo de «Desconocido»**.

### Evidencia 1 — Dos personas distintas etiquetadas con la misma identidad y confianza extrema
![Prueba V1 con dos personas etiquetadas como David Ramirez al 96.2% y 98.8%](evidencias_v1/prueba_v1_dos_personas.jpg)
- **Observación:** A 31.2 FPS con 2 rostros simultáneos, el modelo asignó `David Ramirez` a ambas personas con confianzas de **96.2 %** y **98.8 %** (umbral activo: `0.30`).

### Evidencia 2 — Persona no registrada aceptada como registrada al 96.6 %
![Prueba V1 donde un desconocido con lentes es aceptado como David Ramirez al 96.6%](evidencias_v1/prueba_v1_desconocido_aceptado.jpg)
- **Observación:** A 38.6 FPS, una persona completamente externa al dataset (no registrada) fue clasificada como `David Ramirez` con **96.6 %** de confianza, sin activarse nunca la etiqueta **«Desconocido»**.

### Evidencia 3 — Confianza alta (89.6 %) bajo iluminación distinta
![Prueba V1 con confianza de 89.6% y umbral 0.30](evidencias_v1/prueba_v1_falsa_identidad.jpg)
- **Observación:** A 44.0 FPS, con umbral `0.30`, el sistema seguía emitiendo predicciones con confianza cercana al **90 %** sin margen para rechazar casos ambiguos.

---

## 3. Diagnóstico de Causa Raíz

A partir de las pruebas en vivo, la matriz de confusión, Grad-CAM y una **inspección directa de las imágenes reales en `dataset/`**, identificamos tres causas exactas que explicaban todo el fallo:

### 3.1 Por qué la elección inicial de `MobileNetV3-Large` fue inadecuada para este caso
- `MobileNetV3-Large` está preentrenada en **ImageNet-1K** (perros, autos, muebles, prendas, **gorras**), no en rostros humanos.
- Al contar con solo `333` imágenes de entrenamiento provenientes de una única sesión por persona, una CNN optimizada para objetos genéricos tiende a usar **el rasgo visual más llamativo del cuadro** (colores, accesorios o fondo) en lugar de aprender geometría facial fina. Con solo 333 imágenes, a `MobileNetV3` le resulta muy difícil ignorar un objeto tan prominente como una gorra amarilla brillante.

### 3.2 Hallazgo concreto en el dataset (`train` vs `test`): el atajo de la gorra amarilla y accesorios por sesión
Al comparar los recortes de `train` (Sesión A) contra `test` (Sesión C), encontramos un patrón revelador:
1. **El caso exacto de la gorra amarilla (`P02` vs `P06`):**
   - En **`train` (Sesión A)**, **`P06`** aparece con una **gorra amarilla brillante** y **`P02`** aparece **sin gorra**.
   - En **`test` (Sesión C)**, **`P02` se puso esa misma gorra amarilla** y **`P06` se la quitó**.
   - **Consecuencia:** `MobileNetV3` aprendió el atajo literal **«gorra amarilla = P06»**. Por eso en `test` envió **53 de 55 fotos (96 %) de `P02` a la clase `P06`** y acertó **0 %** en `P06`.
2. **Accesorios distintos entre sesiones en otras identidades:**
   - **`P01`** en `train` está sin lentes (luz cálida interior), mientras en `test` lleva **gafas deportivas oscuras** cubriendo los ojos.
   - **`P04`** en `train` está sin gorra y en `test` lleva **gorra negra**.
3. **Homogeneidad intra-sesión en `train`:** Al tener un solo video por persona en `train`, cada clase quedó asociada a un fondo/iluminación particular, disparando la memorización (`train_acc = 100 %` en 5–7 épocas).

### 3.3 Qué pasó con los umbrales en el Notebook 1
- En el Notebook 1 se entrenó con `label_smoothing = 0.0`. Al memorizar el entrenamiento (`tr_loss ≈ 0.000–0.002`), los *logits* crecieron sin freno y el *softmax* produjo **sobreconfianza severa** (`85 %–99 %`) tanto en conocidos como en desconocidos (`desconocidos_calibracion`).
- Al solaparse ambas distribuciones, subir el umbral penalizaba más rápido a los registrados que a los desconocidos; por eso el criterio de mínimo error promedio colapsó al extremo inferior (**`umbral = 0.30`**), resultando en **`100.00 %` de aceptación errónea de desconocidos** en `test` y en la app en vivo.

---

## 4. Cambios Ejecutados en el Notebook 2 (`entrenamientov2.ipynb` — `FaceNet / VGGFace2`)

Para corregir cada una de las causas raíz identificadas, se ejecutaron cuatro cambios coordinados:

1. **Cambio de arquitectura a `FaceNet` (`InceptionResnetV1` preentrenado en `VGGFace2`):**
   - Preentrenado en **~3.31 millones de rostros** de más de 9,100 personas, su espacio de características de 512 dimensiones ya es inherentemente invariante a gorras, gafas, iluminación y fondo.
   - Se adaptó el preprocesamiento a su estándar oficial: **`160 × 160`**, `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]` (rango `[-1, 1]`).
2. **Actualización y fortalecimiento del dataset (`P02`):**
   - Se incorporaron **más imágenes de `P02` en `train`** (`44 → 65` recortes) y se depuró `P01` (`78 → 70`), pasando `train` de `333` a **`346` imágenes** (con `0` corruptas y `0` duplicados entre sesiones).
3. **Regularización contra sobreconfianza y atajos:**
   - Se activó **`label_smoothing = 0.1`** y **`dropout = 0.4`** para evitar *logits* explosivos y calibrar la confianza *softmax*.
   - Se añadió **`RandomResizedCrop(160, scale=(0.82, 1.0))`** junto con espejo horizontal, rotación ±10° y `ColorJitter` en entrenamiento para romper atajos de bordes/fondo.
4. **Aceleración por GPU Tesla T4 y compatibilidad en local:**
   - Se ejecutó en **GPU Tesla T4** (reduciendo el tiempo total de ~45 min en CPU a ~5 min).
   - Se actualizó `scr/reconocedor.py` para cargar directamente `arch = "facenet_vggface2"` desde `modelo_reconocimientov2.pt`.

---

## 5. Resumen de Resultados del Notebook 2 y Comparativa V1 vs V2

### Laboratorio A/B y Umbral en el Notebook 2
- **Sin sobreajuste severo:** Todos los experimentos con FaceNet alcanzaron `99.16 %–99.72 %` en `validation` (brecha train/val < 1 pp). `E1_feat_ext` lideró globalmente (`99.72 %`, `F1 = 0.9973`), y cumpliendo el requisito de *fine-tuning* se seleccionó **`E4_lr_1e5`** (`partial`, `lr_backbone = 1e-5`, `val_acc = 99.44 %`, `val_f1_macro = 0.9945`, curvas muy estables).
- **Qué pasó con el umbral en el Notebook 2:** Gracias a `VGGFace2` + `label_smoothing = 0.1`, las confianzas de conocidos y desconocidos se separaron limpiamente. El criterio automático eligió **`umbral = 0.65`** (`promedio_errores = 0.1110`), bajando la aceptación de desconocidos en `test` de **`100.00 %` a `6.49 %`** (rechaza correctamente el **`93.51 %`** de los desconocidos) y logrando **`0.00 %` de errores de identidad entre registrados aceptados**.
- **Grad-CAM (V2):** Confirmó que FaceNet mira **nariz, boca, mejillas y ojos**, ignora la gorra amarilla y asigna confianzas bajas (`29 %` y `38 %`) en poses extremas para que el umbral `0.65` los filtre como «Desconocido».

### Evidencia de las Pruebas en Vivo tras los Cambios (Notebook 2 — `FaceNet / VGGFace2`)

Al cargar `modelo_reconocimientov2.pt` en la aplicación local (`scr/app.py`), las pruebas en vivo confirmaron que los cambios resolvieron tanto la precisión de identidad como el rechazo de desconocidos, manteniendo **35–44 FPS en CPU** (más de 3× el mínimo exigido de 10 FPS):

#### Evidencia V2-1 — Reconocimiento en vivo de persona registrada (`Mateo Lopez`, 93.5 %)
![Prueba V2 reconociendo correctamente a Mateo Lopez al 93.5% a 39.2 FPS](evidencias_v2/prueba_v2_mateo_solo.png)
- **Observación:** Con `Umbral: 0.65` y **39.2 FPS** en CPU, el modelo identifica correctamente a `Mateo Lopez` con **93.5 %** de confianza bajo iluminación interior real.

#### Evidencia V2-2 — Reconocimiento correcto de otro integrante con lentes y contraluz (`Richard Herk`, 89.6 %)
![Prueba V2 reconociendo correctamente a Richard Herk al 89.6% a 44.0 FPS](evidencias_v2/prueba_v2_richard.png)
- **Observación:** A **44.0 FPS** en CPU, el modelo identifica correctamente a `Richard Herk` (**89.6 %**) incluso con lentes, iluminación exterior intensa y captura a través de pantalla.

#### Evidencia V2-3 — Prueba multi-rostro simultánea: persona registrada + rechazo de «Desconocido»
![Prueba V2 multi-rostro reconociendo a Mateo Lopez al 90.7% y rechazando a una persona no registrada como Desconocido a 35.9 FPS](evidencias_v2/prueba_v2_multi_desconocido.png)
- **Observación:** En un mismo fotograma (`Rostros: 2`, **35.9 FPS**, `Umbral: 0.65`), el sistema reconoce correctamente a **`Mateo Lopez (90.7 %)`** en caja verde y **rechaza simultáneamente como «Desconocido»** en caja roja a una persona no registrada (incluso llevando gorra negra, sin caer en el atajo de accesorios de la V1).

---

### Tabla Comparativa Consolidada: Notebook 1 vs Notebook 2

| Dimensión / Métrica | Notebook 1 (`entrenamientov1.ipynb`) | Notebook 2 (`entrenamientov2.ipynb`) | Cambio / Mejora |
| :--- | :--- | :--- | :--- |
| **Arquitectura y preentrenamiento** | `MobileNetV3-Large` (`ImageNet-1K`) | `InceptionResnetV1` (`VGGFace2`) | Dominio genérico → dominio facial |
| **Tamaño entrada / Normalización** | `224 × 224` / ImageNet | `160 × 160` / `[-1, 1]` | Estándar nativo FaceNet |
| **Regularización de salida** | `label_smoothing = 0.0` | `label_smoothing = 0.1`, `dropout = 0.4` | Elimina sobreconfianza *softmax* |
| **Dataset `train` (`P02`)** | `333` imágenes (`P02 = 44`) | `346` imágenes (`P02 = 65`) | `+21` ejemplos de `P02` |
| **Hardware de entrenamiento** | CPU (~45 min totales) | GPU Tesla T4 (~5 min totales) | ~9× más rápido |
| **Configuración seleccionada (FT)** | `E2_full` (`val_acc = 61.28 %`) | `E4_lr_1e5` (`val_acc = 99.44 %`) | **+38.16 pp** en validación |
| **Sobreajuste (brecha train/val)** | Severo (~40 pp en los 5 exp.) | Mínimo (< 1 pp; solo leve en `E2_full`) | Resuelto |
| **Exactitud cerrada en `test`** | `30.95 %` (`F1 = 0.2558`) | **`99.23 %`** (`F1 = 0.9922`) | **+68.28 pp** (solo 3 errores/391) |
| **Recall `P02` / `P06` en `test`** | `0.00 %` / `0.00 %` (atajo gorra) | **`98.18 %`** / **`100.00 %`** | Atajo gorra amarilla eliminado |
| **Umbral calibrado** | `0.30` (colapsado por sobreconfianza) | **`0.65`** (separación real) | Rechazo funcional de desconocidos |
| **Aceptación desconocidos (`test`)** | `100.00 %` (0 % rechazo) | **`6.49 %`** (**93.51 %** rechazo) | **-93.51 pp** falsos positivos |
| **Errores identidad aceptados** | `68.91 %` | **`0.00 %`** | **-68.91 pp** (cero confusiones) |
| **Rechazo de registrados (`test`)** | `1.28 %` | `22.76 %` (`77.24 %` ok+aceptados) | Balance conservador en poses extremas |
| **Foco visual en Grad-CAM** | Gafas oscuras, cabello y fondo | Nariz, boca, mejillas y ojos | Rasgos biométricos reales |

---

## 6. Lección Aprendida 

Las pruebas tempranas en vivo con el Notebook 1 no fueron un fracaso del proyecto, sino la **evidencia empírica que permitió diagnosticar el problema real**: combinar un backbone preentrenado en objetos genéricos (`ImageNet`) con un dataset de una sola sesión por persona donde los accesorios (gorra amarilla, gafas) se intercambian entre sesiones induce *shortcut learning* y sobreconfianza *softmax*. Al pasar a un backbone preentrenado en rostros (`VGGFace2`), reforzar `P02` en `train` y añadir `label_smoothing = 0.1`, el sistema pasó de fallar en 7 de cada 10 pruebas a **99.23 % de exactitud cerrada**, **93.51 % de rechazo de desconocidos** y **0.00 % de errores de identidad entre aceptados**.
