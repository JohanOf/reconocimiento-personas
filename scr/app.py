"""Aplicación en tiempo real de reconocimiento de personas en video en vivo.

Integra las cuatro etapas del sistema:
1. Captura continua de la cámara web con OpenCV.
2. Detección y recorte de múltiples rostros con YuNet (`detector.py`).
3. Reconocimiento por lotes con CNN ajustada y umbral (`reconocedor.py`).
4. Suavizado temporal de probabilidades, visualización de cajas/nombres y FPS.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Permite ejecutar tanto `python scr/app.py` como `python -m scr.app`
try:
    from scr.detector import DeteccionRostro, DetectorRostros
    from scr.reconocedor import PrediccionRostro, ReconocedorRostros
except ImportError:
    from detector import DeteccionRostro, DetectorRostros
    from reconocedor import PrediccionRostro, ReconocedorRostros


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CONFIG_DEFECTO = RAIZ_PROYECTO / "config.json"


def calcular_iou(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> float:
    """Calcula Intersection over Union entre dos cajas (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class RastreadorSuavizado:
    """Asocia rostros entre cuadros consecutivos y promedia sus probabilidades.

    Evita que la etiqueta parpadee entre cuadros y permite reutilizar la última
    predicción cuando la clasificación se ejecuta cada N cuadros.
    """

    def __init__(self, ventana: int = 5, ttl_cuadros: int = 10) -> None:
        self.ventana = max(1, int(ventana))
        self.ttl_cuadros = max(1, int(ttl_cuadros))
        self._siguiente_id = 0
        self._tracks: Dict[int, dict] = {}

    def asociar(
        self, detecciones: List[DeteccionRostro], num_cuadro: int
    ) -> List[int]:
        """Devuelve un ID de seguimiento para cada detección del cuadro actual."""
        ids_asignados: List[int] = []
        usados = set()

        for det in detecciones:
            mejor_id = None
            mejor_iou = 0.25  # mínimo de solapamiento para considerar el mismo rostro
            for tid, info in self._tracks.items():
                if tid in usados:
                    continue
                iou = calcular_iou(det.caja_original, info["caja"])
                if iou > mejor_iou:
                    mejor_iou = iou
                    mejor_id = tid

            if mejor_id is None:
                mejor_id = self._siguiente_id
                self._siguiente_id += 1
                self._tracks[mejor_id] = {
                    "caja": det.caja_original,
                    "ultimo_cuadro": num_cuadro,
                    "historial": deque(maxlen=self.ventana),
                }
            else:
                self._tracks[mejor_id]["caja"] = det.caja_original
                self._tracks[mejor_id]["ultimo_cuadro"] = num_cuadro

            usados.add(mejor_id)
            ids_asignados.append(mejor_id)

        # Limpiar rastros inactivos
        expirados = [
            tid
            for tid, info in self._tracks.items()
            if num_cuadro - info["ultimo_cuadro"] > self.ttl_cuadros
        ]
        for tid in expirados:
            del self._tracks[tid]

        return ids_asignados

    def actualizar_probabilidades(self, tid: int, probs: np.ndarray) -> None:
        if tid in self._tracks:
            self._tracks[tid]["historial"].append(probs)

    def obtener_promedio(self, tid: int) -> Optional[np.ndarray]:
        info = self._tracks.get(tid)
        if not info or len(info["historial"]) == 0:
            return None
        return np.mean(np.stack(list(info["historial"]), axis=0), axis=0)


def cargar_config(ruta_config: Path) -> dict:
    """Carga la configuración base desde JSON si existe."""
    defaults = {
        "ruta_modelo": "modelo_reconocimiento.pt",
        "ruta_detector": "scripts/extraccion_rostros/face_detection_yunet_2026may.onnx",
        "camara": 0,
        "umbral": None,
        "confianza_detector": 0.85,
        "margen_recorte": 0.15,
        "min_rostro": 60,
        "max_lado_detector": 640,
        "cada_n_cuadros": 2,
        "ventana_suavizado": 5,
        "espejo": True,
        "nombres_personas": {},
    }
    if ruta_config.is_file():
        with ruta_config.open("r", encoding="utf-8") as f:
            datos = json.load(f)
        defaults.update(datos)
    return defaults


def resolver_ruta(valor: str) -> Path:
    p = Path(valor)
    return p if p.is_absolute() else (RAIZ_PROYECTO / p)


def dibujar_resultados(
    frame: np.ndarray,
    detecciones: List[DeteccionRostro],
    predicciones: List[Optional[PrediccionRostro]],
    fps: float,
    umbral: float,
    dispositivo: str,
) -> np.ndarray:
    """Dibuja cajas de rostro, etiquetas con confianza y barra de estado."""
    for det, pred in zip(detecciones, predicciones):
        x1, y1, x2, y2 = det.caja_original
        if pred is None:
            color = (180, 180, 180)
            texto = "Analizando..."
        elif pred.es_desconocido:
            color = (40, 60, 230)  # Rojo en BGR
            texto = f"Desconocido ({pred.confianza * 100:.1f}%)"
        else:
            color = (50, 190, 50)  # Verde en BGR
            texto = f"{pred.etiqueta} ({pred.confianza * 100:.1f}%)"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), baseline = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
        )
        y_texto = max(th + 10, y1 - 8)
        cv2.rectangle(
            frame,
            (x1, y_texto - th - 6),
            (x1 + tw + 8, y_texto + baseline),
            color,
            -1,
        )
        cv2.putText(
            frame,
            texto,
            (x1 + 4, y_texto - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Barra superior de métricas en tiempo real (FPS, rostros y umbral)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 38), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    estado = (
        f"FPS: {fps:4.1f} | Rostros: {len(detecciones)} | "
        f"Umbral: {umbral:.2f} (+/-) | {dispositivo.upper()} | [Q] Salir"
    )
    cv2.putText(
        frame,
        estado,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return frame


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aplicación de reconocimiento de personas en video en vivo."
    )
    parser.add_argument(
        "--config", type=Path, default=CONFIG_DEFECTO, help="Ruta a config.json"
    )
    parser.add_argument("--modelo", type=str, help="Ruta al archivo .pt entrenado")
    parser.add_argument("--detector", type=str, help="Ruta al modelo YuNet ONNX")
    parser.add_argument("--camara", type=int, help="Índice de la cámara web (ej. 0)")
    parser.add_argument(
        "--umbral", type=float, help="Umbral de confianza para aceptar identidad [0-1]"
    )
    parser.add_argument(
        "--cada-n-cuadros",
        type=int,
        help="Ejecuta la CNN cada N cuadros para mayor fluidez (ej. 1 o 2)",
    )
    parser.add_argument(
        "--suavizado",
        type=int,
        help="Cantidad de cuadros para promediar probabilidades por rostro",
    )
    parser.add_argument(
        "--dispositivo",
        type=str,
        choices=["cpu", "cuda"],
        help="Forzar ejecución en cpu o cuda",
    )
    parser.add_argument(
        "--sin-espejo",
        action="store_true",
        help="Desactiva el efecto espejo en la vista de cámara",
    )
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()
    cfg = cargar_config(args.config)

    ruta_modelo = resolver_ruta(args.modelo or cfg["ruta_modelo"])
    ruta_detector = resolver_ruta(args.detector or cfg["ruta_detector"])
    indice_camara = args.camara if args.camara is not None else int(cfg["camara"])
    umbral = args.umbral if args.umbral is not None else cfg["umbral"]
    cada_n = max(1, int(args.cada_n_cuadros or cfg["cada_n_cuadros"]))
    ventana = max(1, int(args.suavizado or cfg["ventana_suavizado"]))
    espejo = False if args.sin_espejo else bool(cfg.get("espejo", True))

    detector = DetectorRostros(
        ruta_modelo=ruta_detector,
        confianza=cfg["confianza_detector"],
        margen=cfg["margen_recorte"],
        min_rostro=cfg["min_rostro"],
        max_lado=cfg["max_lado_detector"],
    )
    reconocedor = ReconocedorRostros(
        ruta_modelo=ruta_modelo,
        umbral=umbral,
        dispositivo=args.dispositivo,
        nombres_personas=cfg.get("nombres_personas", {}),
    )
    rastreador = RastreadorSuavizado(ventana=ventana)

    print(f"Modelo cargado     : {ruta_modelo.name} ({reconocedor.arch})")
    print(f"Clases registradas : {reconocedor.classes}")
    print(f"Dispositivo        : {reconocedor.device}")
    print(f"Umbral activo      : {reconocedor.umbral:.2f} (teclas '+' y '-' para ajustar)")
    print(f"Detector YuNet     : {ruta_detector.name} (margen={detector.margen})")

    cap = cv2.VideoCapture(indice_camara)
    if not cap.isOpened():
        raise RuntimeError(
            f"No se pudo abrir la cámara con índice {indice_camara}. "
            "Prueba con --camara 1 o verifica que no esté ocupada por otra app."
        )

    ventana_titulo = "Reconocimiento de Personas en Tiempo Real"
    fps_suavizado = 0.0
    t_anterior = time.perf_counter()
    num_cuadro = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Fin de la captura o error leyendo fotograma.")
                break

            if espejo:
                frame = cv2.flip(frame, 1)

            detecciones = detector.detectar(frame)
            ids_tracks = rastreador.asociar(detecciones, num_cuadro)

            # Ejecutar la CNN cada N cuadros o cuando aparece un rostro nuevo sin historial
            indices_a_evaluar = [
                i
                for i, tid in enumerate(ids_tracks)
                if (num_cuadro % cada_n == 0) or (rastreador.obtener_promedio(tid) is None)
            ]

            if indices_a_evaluar:
                recortes = [detecciones[i].recorte_bgr for i in indices_a_evaluar]
                preds_nuevas = reconocedor.predecir_lote(recortes)
                for idx_det, pred in zip(indices_a_evaluar, preds_nuevas):
                    rastreador.actualizar_probabilidades(
                        ids_tracks[idx_det], pred.probabilidades
                    )

            predicciones_finales: List[Optional[PrediccionRostro]] = []
            for tid in ids_tracks:
                probs_media = rastreador.obtener_promedio(tid)
                if probs_media is None:
                    predicciones_finales.append(None)
                else:
                    predicciones_finales.append(
                        reconocedor.interpretar_probabilidades(probs_media)
                    )

            # Cálculo de FPS reales (media móvil exponencial)
            ahora = time.perf_counter()
            dt = max(ahora - t_anterior, 1e-6)
            t_anterior = ahora
            fps_inst = 1.0 / dt
            fps_suavizado = (
                fps_inst if fps_suavizado == 0.0 else (0.85 * fps_suavizado + 0.15 * fps_inst)
            )

            frame_vis = dibujar_resultados(
                frame,
                detecciones,
                predicciones_finales,
                fps_suavizado,
                reconocedor.umbral,
                reconocedor.device.type,
            )
            cv2.imshow(ventana_titulo, frame_vis)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):  # q o ESC
                break
            elif tecla in (ord("+"), ord("=")):
                reconocedor.umbral = min(0.99, round(reconocedor.umbral + 0.05, 2))
            elif tecla in (ord("-"), ord("_")):
                reconocedor.umbral = max(0.05, round(reconocedor.umbral - 0.05, 2))

            num_cuadro += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
