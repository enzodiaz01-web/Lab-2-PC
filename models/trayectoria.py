"""Modelo de una trayectoria peatonal con soporte clásico (Lab 1) y vectorizado (Lab 2)."""

import math
from dataclasses import dataclass, field

import numpy as np

from .observacion import Observacion


@dataclass
class Trayectoria:
    """Representa las observaciones y cálculos cinemáticos propios de un peatón."""

    id_peaton: int
    observaciones: list[Observacion] = field(default_factory=list)

    # --- Métodos originales del Laboratorio 1 (conservados para continuidad y benchmark) ---

    def calcular_distancia_total(self) -> float:
        """Calcula la distancia acumulada punto a punto en metros (implementación iterativa Lab 1)."""
        if len(self.observaciones) < 2:
            return 0.0

        distancia = 0.0
        for i in range(1, len(self.observaciones)):
            p1 = self.observaciones[i - 1]
            p2 = self.observaciones[i]
            distancia += math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)

        return distancia

    def calcular_desplazamiento(self) -> float:
        """Calcula el desplazamiento neto en línea recta entre el inicio y el final."""
        if len(self.observaciones) < 2:
            return 0.0

        inicio = self.observaciones[0]
        fin = self.observaciones[-1]
        return math.sqrt((fin.x - inicio.x) ** 2 + (fin.y - inicio.y) ** 2)

    def calcular_velocidad_media(self, fps: float) -> float:
        """Calcula la velocidad media (m/s) usando la frecuencia de muestreo del experimento."""
        if len(self.observaciones) < 2 or fps <= 0:
            return 0.0

        delta_frames = self.observaciones[-1].frame - self.observaciones[0].frame
        if delta_frames <= 0:
            return 0.0

        tiempo_total_segundos = delta_frames / fps
        distancia_total = self.calcular_distancia_total()
        return distancia_total / tiempo_total_segundos

    def calcular_eficiencia_espacial(self) -> float:
        """Calcula la eficiencia espacial de la trayectoria E = D / D_r."""
        dr = self.calcular_distancia_total()
        if dr <= 0 or len(self.observaciones) < 2:
            return 0.0
        return self.calcular_desplazamiento() / dr

    # --- Métodos vectorizados con NumPy (Laboratorio 2) ---

    def calcular_distancia_vectorizada(self) -> float:
        """Calcula la distancia acumulada mediante diferencias vectorizadas de NumPy."""
        if len(self.observaciones) < 2:
            return 0.0
        xs = np.fromiter((o.x for o in self.observaciones), dtype=np.float64, count=len(self.observaciones))
        ys = np.fromiter((o.y for o in self.observaciones), dtype=np.float64, count=len(self.observaciones))
        return float(np.hypot(np.diff(xs), np.diff(ys)).sum())
