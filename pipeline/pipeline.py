"""Coordinación secuencial de etapas de procesamiento."""

import time
from typing import Any

from .contexto import ContextoPipeline
from .etapa import EtapaPipeline


class Pipeline:
    """Ejecuta una colección de etapas sobre un contexto compartido con trazabilidad."""

    def __init__(self, etapas: list[EtapaPipeline[Any, Any]]) -> None:
        self._etapas = list(etapas)

    def ejecutar(self, contexto: ContextoPipeline) -> bool:
        """Pasa cada resultado a la etapa siguiente gestionando errores y tiempos."""
        resultado: Any = None
        t_inicio_total = time.perf_counter()

        for etapa in self._etapas:
            nombre_etapa = type(etapa).__name__
            t0 = time.perf_counter()
            print(f"Ejecutando etapa: {nombre_etapa}...", flush=True)
            try:
                resultado = etapa.ejecutar(resultado, contexto)
            except NotImplementedError as error:
                detalle = str(error) or "Etapa pendiente de implementación"
                print(f"Pipeline detenido en {nombre_etapa}: {detalle}.")
                return False
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                print(f"Error controlado en {nombre_etapa}: {error}")
                return False
            duracion = time.perf_counter() - t0
            print(f"  -> {nombre_etapa} completada en {duracion:.2f} s", flush=True)

        t_total = time.perf_counter() - t_inicio_total
        print(f"Pipeline completado exitosamente en {t_total:.2f} s.")
        return True
