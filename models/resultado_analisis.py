"""Resultados consolidados de los análisis realizados sobre varios experimentos."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .experimento import Experimento


@dataclass
class ResultadoAnalisis:
    """Conserva los experimentos, comparaciones globales, benchmarks y puntos de extensión."""

    experimentos: list[Experimento]
    comparacion: dict[str, Any]
    df_benchmark: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_estadisticos: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_atipicos: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_comparacion_experimentos: pd.DataFrame = field(default_factory=pd.DataFrame)
    rutas_graficos: list[str] = field(default_factory=list)
    # Puntos de extensión para Modelado Matemático con SciPy (Sección 7)
    df_espaciamiento: pd.DataFrame = field(default_factory=pd.DataFrame)
    resultados_modelos: dict[str, Any] = field(default_factory=dict)
