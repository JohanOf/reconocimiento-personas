"""Módulo de detección y recorte de rostros usando OpenCV YuNet.

Reutiliza exactamente el mismo detector ONNX y el mismo criterio de recorte
(margen del 15 % por lado sin deformar) empleados en la construcción del dataset
(`scripts/extraccion_rostros/capturar_rostros.py`).
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class DeteccionRostro:
    """Representa un rostro detectado en un fotograma."""

    caja_original: Tuple[int, int, int, int]  # (x1, y1, x2, y2) del detector
    caja_recorte: Tuple[int, int, int, int]   # (x1, y1, x2, y2) con margen aplicado
    recorte_bgr: np.ndarray                   # Imagen recortada en formato BGR
    confianza: float                          # Confianza del detector YuNet


def recortar_rostro(
    frame: np.ndarray,
    caja: Tuple[float, float, float, float],
    margen: float = 0.15,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Recorta un rostro aplicando un margen proporcional por lado, sin deformar.

    Esta función replica exactamente `recortar_rostro` de `capturar_rostros.py`
    para garantizar consistencia entre entrenamiento e inferencia en vivo.
    """
    h_img, w_img = frame.shape[:2]
    x, y, w, h = map(float, caja[:4])
    x1 = max(0, math.floor(x - margen * w))
    y1 = max(0, math.floor(y - margen * h))
    x2 = min(w_img, math.ceil(x + w * (1.0 + margen)))
    y2 = min(h_img, math.ceil(y + h * (1.0 + margen)))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


class DetectorRostros:
    """Detector de rostros basado en OpenCV FaceDetectorYN (YuNet)."""

    def __init__(
        self,
        ruta_modelo: Path | str,
        confianza: float = 0.85,
        margen: float = 0.15,
        min_rostro: int = 60,
        max_lado: int = 640,
    ) -> None:
        self.ruta_modelo = Path(ruta_modelo)
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo YuNet en: {self.ruta_modelo}"
            )

        self.confianza = float(confianza)
        self.margen = float(margen)
        self.min_rostro = int(min_rostro)
        self.max_lado = int(max_lado)

        self._detector = cv2.FaceDetectorYN.create(
            str(self.ruta_modelo),
            "",
            (320, 320),
            score_threshold=self.confianza,
            nms_threshold=0.3,
            top_k=5000,
        )

    def detectar(self, frame: np.ndarray) -> List[DeteccionRostro]:
        """Detecta todos los rostros presentes en `frame` y devuelve sus recortes."""
        if frame is None or frame.size == 0:
            return []

        alto, ancho = frame.shape[:2]
        escala = min(1.0, self.max_lado / max(alto, ancho))
        if escala < 1.0:
            pequeno = cv2.resize(
                frame,
                (max(1, round(ancho * escala)), max(1, round(alto * escala))),
            )
        else:
            pequeno = frame

        ph, pw = pequeno.shape[:2]
        self._detector.setInputSize((pw, ph))
        _, caras = self._detector.detect(pequeno)

        if caras is None or len(caras) == 0:
            return []

        detecciones: List[DeteccionRostro] = []
        factor_x = ancho / pw
        factor_y = alto / ph

        for cara in caras:
            x = float(cara[0]) * factor_x
            y = float(cara[1]) * factor_y
            w = float(cara[2]) * factor_x
            h = float(cara[3]) * factor_y
            score = float(cara[-1])

            if min(w, h) < self.min_rostro:
                continue

            recorte, caja_recorte = recortar_rostro(frame, (x, y, w, h), self.margen)
            if recorte.size == 0:
                continue

            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(ancho, int(round(x + w)))
            y2 = min(alto, int(round(y + h)))

            detecciones.append(
                DeteccionRostro(
                    caja_original=(x1, y1, x2, y2),
                    caja_recorte=caja_recorte,
                    recorte_bgr=recorte,
                    confianza=score,
                )
            )

        return detecciones
