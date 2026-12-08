"""Punto de entrada por línea de comandos (CLI) para el Laboratorio 2 de Dinámica Peatonal."""

import argparse
from pathlib import Path
from typing import Sequence

from pipeline.contexto import ContextoPipeline
from pipeline.pipeline import Pipeline
from stages import (
    AnalisisEspacial,
    AnalisisEstadistico,
    AnalisisIndividual,
    CargaExperimentos,
    ComparacionExperimentos,
    ExportacionResultados,
    GeneracionVisualizaciones,
    PreparacionTrayectorias,
)


def crear_parser() -> argparse.ArgumentParser:
    """Crea el analizador de argumentos de línea de comandos para ejecución reproducible."""
    parser = argparse.ArgumentParser(
        description="Pipeline científico reproducible: Análisis Numérico y Estadístico de Dinámica Peatonal."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./data"),
        help="Archivo o directorio de entrada con registros PeTrack .txt (por defecto: ./data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./results"),
        help="Directorio de salida para tablas CSV/JSON y gráficos (por defecto: ./results).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Fuerza una frecuencia de muestreo fija (FPS). Si se omite, se usa el encabezado de cada archivo (16 FPS por defecto).",
    )
    parser.add_argument(
        "--ventana-suavizado",
        type=int,
        default=9,
        help="Tamaño de ventana k para la media móvil por trayectoria (por defecto: 9 frames).",
    )
    parser.add_argument(
        "--ventana-flujo",
        type=float,
        default=5.0,
        help="Intervalo temporal en segundos para la evolución del flujo de cruce J(t) (por defecto: 5.0 s).",
    )
    parser.add_argument(
        "--bins-x",
        type=int,
        default=32,
        help="Número de celdas longitudinales del mapa de calor en [-4, 4] m (por defecto: 32 -> 0.25 m).",
    )
    parser.add_argument(
        "--bins-y",
        type=int,
        default=20,
        help="Número de celdas transversales del mapa de calor en [0, 5] m (por defecto: 20 -> 0.25 m).",
    )
    parser.add_argument(
        "--benchmark-reps",
        type=int,
        default=5,
        help="Número de repeticiones para el benchmark iterativo Lab 1 vs. NumPy (por defecto: 5).",
    )
    parser.add_argument(
        "--formato-graficos",
        choices=("png", "svg"),
        default="png",
        help="Formato de exportación de las visualizaciones científicas (png o svg).",
    )
    parser.add_argument(
        "--omitir-datos-validados",
        action="store_true",
        help="Si se indica, omite escribir los CSV completos de observaciones validadas por experimento.",
    )
    return parser


def main(argumentos: Sequence[str] | None = None) -> int:
    """Configura y ejecuta secuencialmente las etapas del pipeline."""
    cfg = crear_parser().parse_args(argumentos)
    if cfg.ventana_suavizado < 1:
        print("Error: --ventana-suavizado debe ser un entero >= 1.")
        return 1
    if cfg.ventana_flujo <= 0:
        print("Error: --ventana-flujo debe ser > 0.")
        return 1

    contexto = ContextoPipeline(
        ruta_entrada=cfg.input,
        ruta_salida=cfg.output,
        fps=cfg.fps,
        ventana_suavizado=cfg.ventana_suavizado,
        ventana_flujo_s=cfg.ventana_flujo,
        bins_x=cfg.bins_x,
        bins_y=cfg.bins_y,
        repeticiones_benchmark=cfg.benchmark_reps,
        formato_graficos=cfg.formato_graficos,
        exportar_observaciones_validadas=not cfg.omitir_datos_validados,
    )

    etapas = [
        CargaExperimentos(),
        PreparacionTrayectorias(),
        AnalisisIndividual(),
        AnalisisEstadistico(),
        AnalisisEspacial(),
        ComparacionExperimentos(),
        # Punto de inserción para Modelado Matemático con SciPy (Sección 7 / Vis. 6 y 7)
        GeneracionVisualizaciones(),
        ExportacionResultados(),
    ]
    pipeline = Pipeline(etapas)

    print("Configuración seleccionada:")
    print(f"  Entrada: {contexto.ruta_entrada}")
    print(f"  Salida:  {contexto.ruta_salida}")
    frecuencia = (
        f"{contexto.fps} FPS (forzada por CLI)"
        if contexto.fps is not None
        else f"automática desde encabezado PeTrack (respaldo: {contexto.fps_por_defecto} FPS)"
    )
    print(f"  Frecuencia: {frecuencia}")
    print(f"  Ventana media móvil (k): {contexto.ventana_suavizado} frames")
    print(f"  Grilla espacial: {contexto.bins_x}x{contexto.bins_y} celdas | Formato gráficos: {contexto.formato_graficos.upper()}")

    return 0 if pipeline.ejecutar(contexto) else 1


if __name__ == "__main__":
    raise SystemExit(main())
