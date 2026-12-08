"""Entidad que agrupa los datos, DataFrames y resultados de un experimento."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .observacion import Observacion
from .trayectoria import Trayectoria


@dataclass
class Experimento:
    """Representa un ensayo experimental con estructuras heredadas (Lab 1) y tabulares (Lab 2)."""

    nombre: str
    observaciones: list[Observacion] = field(default_factory=list)
    trayectorias: list[Trayectoria] = field(default_factory=list)
    resultados_individuales: dict[int, dict[str, float]] = field(default_factory=dict)
    resultados_colectivos: dict[str, float] = field(default_factory=dict)

    # Extensiones del Laboratorio 2 (Pandas / NumPy)
    metadatos: dict[str, Any] = field(default_factory=dict)
    reporte_validacion: dict[str, Any] = field(default_factory=dict)
    df_crudo: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_observaciones: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_peatones: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_serie_temporal: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_flujo_temporal: pd.DataFrame = field(default_factory=pd.DataFrame)
    estadisticos_velocidad: dict[str, dict[str, float]] = field(default_factory=dict)
    mapa_ocupacion: np.ndarray | None = None
    mapa_densidad_media: np.ndarray | None = None
    bordes_x_mapa: np.ndarray | None = None
    bordes_y_mapa: np.ndarray | None = None
