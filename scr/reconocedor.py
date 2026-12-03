"""Módulo de reconocimiento facial mediante la CNN ajustada por fine-tuning.

Carga el paquete exportado (`modelo_reconocimiento.pt`), reconstruye la
arquitectura exacta y aplica el mismo preprocesamiento determinista usado en
validación y prueba en `notebooks/entrenamiento.ipynb`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


@dataclass
class PrediccionRostro:
    """Resultado de clasificación para un recorte de rostro."""

    etiqueta: str                # Nombre de clase o "Desconocido"
    clase_cruda: str             # Mejor clase antes del umbral
    confianza: float             # Confianza máxima softmax en [0, 1]
    es_desconocido: bool         # True si confianza < umbral
    probabilidades: np.ndarray   # Vector completo softmax de longitud num_classes


def construir_modelo(
    arch: str,
    num_clases: int,
    dropout: float = 0.0,
) -> nn.Module:
    """Reconstruye la arquitectura exacta sin descargar pesos de ImageNet."""
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        ultima = model.classifier[-1]
        model.classifier[-1] = nn.Linear(ultima.in_features, num_clases)
        if dropout > 0:
            model.classifier.insert(len(model.classifier) - 1, nn.Dropout(dropout))
        return model

    if arch == "resnet18":
        model = models.resnet18(weights=None)
        in_f = model.fc.in_features
        model.fc = (
            nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_clases))
            if dropout > 0
            else nn.Linear(in_f, num_clases)
        )
        return model

    if arch == "facenet_vggface2":
        from facenet_pytorch import InceptionResnetV1

        model = InceptionResnetV1(
            pretrained=None,
            classify=False,
            dropout_prob=dropout if dropout > 0 else 0.4,
        )
        model.classify = True
        model.logits = nn.Linear(512, num_clases)
        return model

    raise ValueError(f"Arquitectura no soportada en inferencia: {arch}")


class ReconocedorRostros:
    """Carga el checkpoint `.pt` y clasifica recortes de rostro con umbral."""

    def __init__(
        self,
        ruta_modelo: Path | str,
        umbral: Optional[float] = None,
        dispositivo: Optional[str] = None,
        nombres_personas: Optional[Dict[str, str]] = None,
    ) -> None:
        self.ruta_modelo = Path(ruta_modelo)
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado en: {self.ruta_modelo}\n"
                "Descárgalo desde la carpeta compartida de Google Drive según el README."
            )

        if dispositivo:
            self.device = torch.device(dispositivo)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(self.ruta_modelo, map_location=self.device, weights_only=False)

        self.arch: str = ckpt["arch"]
        self.classes: List[str] = list(ckpt["classes"])
        self.num_classes: int = int(ckpt.get("num_classes", len(self.classes)))
        self.dropout: float = float(ckpt.get("dropout", 0.0))
        self.img_size: int = int(ckpt.get("img_size", 224))
        self.mean: List[float] = list(ckpt.get("mean", [0.485, 0.456, 0.406]))
        self.std: List[float] = list(ckpt.get("std", [0.229, 0.224, 0.225]))
        self.umbral_checkpoint: float = float(ckpt.get("threshold", 0.5))
        self.umbral: float = (
            float(umbral) if umbral is not None else self.umbral_checkpoint
        )
        self.nombres_personas: Dict[str, str] = dict(nombres_personas or {})

        self.model = construir_modelo(
            self.arch, self.num_classes, dropout=self.dropout
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # Preprocesamiento determinista idéntico a `tf_eval` del entrenamiento
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )

    def _preprocesar_bgr(self, recorte_bgr: np.ndarray) -> torch.Tensor:
        """Convierte un recorte BGR de OpenCV al tensor normalizado RGB."""
        rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        return self.transform(img_pil)

    def interpretar_probabilidades(self, probs: np.ndarray) -> PrediccionRostro:
        """Aplica la regla de umbral sobre un vector de probabilidades softmax."""
        idx = int(np.argmax(probs))
        confianza = float(probs[idx])
        clase_cruda = self.classes[idx]
        es_desconocido = confianza < self.umbral
        if es_desconocido:
            etiqueta = "Desconocido"
        else:
            etiqueta = self.nombres_personas.get(clase_cruda, clase_cruda)
        return PrediccionRostro(
            etiqueta=etiqueta,
            clase_cruda=clase_cruda,
            confianza=confianza,
            es_desconocido=es_desconocido,
            probabilidades=probs,
        )

    @torch.no_grad()
    def predecir_lote(self, recortes_bgr: Sequence[np.ndarray]) -> List[PrediccionRostro]:
        """Clasifica varios rostros en un único pase por lotes (batch)."""
        if not recortes_bgr:
            return []

        lote = torch.stack([self._preprocesar_bgr(r) for r in recortes_bgr]).to(
            self.device
        )
        logits = self.model(lote)
        probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
        return [self.interpretar_probabilidades(p) for p in probs_batch]

    def predecir(self, recorte_bgr: np.ndarray) -> PrediccionRostro:
        """Clasifica un único recorte de rostro."""
        return self.predecir_lote([recorte_bgr])[0]
