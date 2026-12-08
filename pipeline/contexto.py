"""Configuración reproducible de una ejecución del pipeline."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContextoPipeline:
    """Contiene las opciones de configuración y parámetros reproducibles del pipeline."""

    ruta_entrada: Path
    ruta_salida: Path
    fps: float | None = None
    fps_por_defecto: float = 16.0
    ventana_suavizado: int = 9
    ancho_corredor: float = 5.0
    x_min_area: float = -4.0
    x_max_area: float = 4.0
    y_min_area: float = 0.0
    y_max_area: float = 5.0
    x_linea_flujo: float = 0.0
    ventana_flujo_s: float = 5.0
    bins_x: int = 32
    bins_y: int = 20
    umbral_detencion_ms: float = 0.2
    multiplicador_iqr: float = 1.5
    repeticiones_benchmark: int = 5
    formato_graficos: str = "png"
    exportar_observaciones_validadas: bool = True

    def a_diccionario(self) -> dict[str, Any]:
        """Serializa los parámetros de configuración a tipos compatibles con JSON."""
        datos = asdict(self)
        datos["ruta_entrada"] = str(self.ruta_entrada)
        datos["ruta_salida"] = str(self.ruta_salida)
        return datos
