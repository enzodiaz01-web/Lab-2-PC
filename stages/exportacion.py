"""Etapa de exportación de datos procesados, tablas estadísticas y configuración reproducible."""

import csv
from datetime import datetime, timezone
import json
import platform
import re
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

CLAVES_RESUMEN = (
    "num_peatones",
    "velocidad_media",
    "densidad_media",
    "flujo_peatonal",
    "distancia_media",
    "tiempo_medio",
    "eficiencia_media",
    "flujo_especifico_teorico",
    "flujo_especifico_q_medio",
    "fps_usado",
)
CLAVES_DENSIDAD_FLUJO = (
    "area_referencia_m2",
    "densidad_media",
    "densidad_maxima",
    "densidad_std",
    "correlacion_densidad_velocidad",
    "peatones_cruzan_linea",
    "intervalo_flujo_s",
    "flujo_peatonal",
    "flujo_especifico",
    "flujo_especifico_q_medio",
)
PATRON_ZONA = re.compile(r"^(zona_.+)_(peatones|velocidad_media|tiempo_medio)$")

Fila = dict[str, Any]


class ExportacionResultados(EtapaPipeline[ResultadoAnalisis, None]):
    """Exporta resultados tabulares (CSV), resúmenes (JSON) y configuración reproducible."""

    def ejecutar(
        self,
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
    ) -> None:
        """Guarda todos los artefactos tabulares y de configuración en ruta_salida."""
        self._exportar(resultados, contexto)
        print(f"Resultados y gráficos exportados en: {contexto.ruta_salida}")

    def _exportar(
        self,
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
    ) -> None:
        ruta_salida = Path(contexto.ruta_salida)
        ruta_salida.mkdir(parents=True, exist_ok=True)
        experimentos = resultados.experimentos

        # 1. Tablas heredadas de Laboratorio 1 (continuidad garantizada)
        dfs_peatones = [e.df_peatones for e in experimentos if not e.df_peatones.empty]
        if dfs_peatones:
            pd.concat(dfs_peatones, ignore_index=True).to_csv(
                ruta_salida / "resultados_individuales.csv",
                index=False,
                lineterminator="\n",
            )
        else:
            columnas_ind, filas_ind = self._tabla_individual(experimentos)
            self._escribir_csv(ruta_salida / "resultados_individuales.csv", columnas_ind, filas_ind)

        tablas_compat: dict[str, tuple[list[str], list[Fila]]] = {
            "resumen_experimentos.csv": self._tabla_por_claves(experimentos, CLAVES_RESUMEN),
            "resultados_zonas.csv": self._tabla_zonas(experimentos),
            "densidad_flujo.csv": self._tabla_por_claves(experimentos, CLAVES_DENSIDAD_FLUJO),
        }
        for nombre, (columnas, filas) in tablas_compat.items():
            self._escribir_csv(ruta_salida / nombre, columnas, filas)

        # 2. Nuevas tablas científicas del Laboratorio 2 (Pandas DataFrames)
        df_validacion = pd.DataFrame(
            [e.reporte_validacion for e in experimentos if e.reporte_validacion]
        )
        if not df_validacion.empty:
            df_validacion.to_csv(
                ruta_salida / "reporte_validacion.csv", index=False, lineterminator="\n"
            )

        if not resultados.df_estadisticos.empty:
            resultados.df_estadisticos.to_csv(
                ruta_salida / "estadisticos_velocidad.csv", index=False, lineterminator="\n"
            )

        if not resultados.df_atipicos.empty:
            resultados.df_atipicos.to_csv(
                ruta_salida / "analisis_atipicos_iqr.csv", index=False, lineterminator="\n"
            )

        if not resultados.df_benchmark.empty:
            resultados.df_benchmark.to_csv(
                ruta_salida / "benchmark_vectorizacion.csv", index=False, lineterminator="\n"
            )

        if not resultados.df_comparacion_experimentos.empty:
            resultados.df_comparacion_experimentos.to_csv(
                ruta_salida / "comparacion_experimentos.csv", index=False, lineterminator="\n"
            )

        # Series temporales por frame y evolución temporal del flujo por ventanas
        dfs_st = [e.df_serie_temporal for e in experimentos if not e.df_serie_temporal.empty]
        if dfs_st:
            pd.concat(dfs_st, ignore_index=True).to_csv(
                ruta_salida / "series_temporales_experimentos.csv",
                index=False,
                float_format="%.5f",
                lineterminator="\n",
            )

        dfs_ft = [e.df_flujo_temporal for e in experimentos if not e.df_flujo_temporal.empty]
        if dfs_ft:
            pd.concat(dfs_ft, ignore_index=True).to_csv(
                ruta_salida / "evolucion_flujo_temporal.csv",
                index=False,
                float_format="%.5f",
                lineterminator="\n",
            )

        # Exportación de cuadrículas espaciales 2D (ocupación acumulada vs densidad instantánea)
        df_celdas = self._construir_tabla_mapas_calor(experimentos)
        if not df_celdas.empty:
            df_celdas.to_csv(
                ruta_salida / "mapas_calor_espaciales.csv",
                index=False,
                float_format="%.5f",
                lineterminator="\n",
            )

        # Exportación de datos procesados y validados por experimento (Sección 11)
        if contexto.exportar_observaciones_validadas:
            carpeta_val = ruta_salida / "datos_validados"
            carpeta_val.mkdir(parents=True, exist_ok=True)
            columnas_exportar = [
                "experimento",
                "id_peaton",
                "frame",
                "tiempo_s",
                "x",
                "y",
                "z",
                "en_corredor_central",
                "distancia_paso",
                "dt",
                "rapidez",
                "aceleracion_tangencial",
                "rapidez_suavizada",
                "es_atipico_iqr",
            ]
            for exp in experimentos:
                if exp.df_observaciones.empty:
                    continue
                cols_presentes = [c for c in columnas_exportar if c in exp.df_observaciones.columns]
                exp.df_observaciones[cols_presentes].to_csv(
                    carpeta_val / f"{exp.nombre}_validado.csv",
                    index=False,
                    float_format="%.5f",
                    lineterminator="\n",
                )
        # 2B. Tablas de vecinos cercanos y modelado matemático con SciPy (Sección 7)
        if not resultados.df_espaciamiento.empty:
            resultados.df_espaciamiento.to_csv(
                ruta_salida / "espaciamiento_vecinos_s10.csv",
                index=False,
                float_format="%.5f",
                lineterminator="\n",
            )

        if resultados.resultados_modelos:
            df_params = resultados.resultados_modelos.get("df_parametros", pd.DataFrame())
            if isinstance(df_params, pd.DataFrame) and not df_params.empty:
                df_params.to_csv(
                    ruta_salida / "modelos_parametros.csv",
                    index=False,
                    float_format="%.6f",
                    lineterminator="\n",
                )

            df_met = resultados.resultados_modelos.get("df_metricas", pd.DataFrame())
            if isinstance(df_met, pd.DataFrame) and not df_met.empty:
                df_met.to_csv(
                    ruta_salida / "modelos_metricas.csv",
                    index=False,
                    float_format="%.6f",
                    lineterminator="\n",
                )

            df_val_exp = resultados.resultados_modelos.get(
                "df_validacion_experimentos", pd.DataFrame()
            )
            if isinstance(df_val_exp, pd.DataFrame) and not df_val_exp.empty:
                df_val_exp.to_csv(
                    ruta_salida / "modelos_validacion_experimentos.csv",
                    index=False,
                    float_format="%.6f",
                    lineterminator="\n",
                )

        

        # 3. Exportación de JSON comparativo y configuración reproducible de ejecución
        self._escribir_json(ruta_salida / "comparacion.json", resultados.comparacion)
        config_reproducible = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "parametros_contexto": contexto.a_diccionario(),
            "entorno": {
                "python": platform.python_version(),
                "plataforma": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "matplotlib": matplotlib.__version__,
                "scipy": scipy.__version__,
            },
            "archivos_graficos_generados": resultados.rutas_graficos,
        }
        self._escribir_json(ruta_salida / "configuracion_ejecucion.json", config_reproducible)

    def _construir_tabla_mapas_calor(self, experimentos: list[Experimento]) -> pd.DataFrame:
        bloques: list[pd.DataFrame] = []
        for exp in experimentos:
            if (
                exp.mapa_ocupacion is None
                or exp.mapa_densidad_media is None
                or exp.bordes_x_mapa is None
                or exp.bordes_y_mapa is None
            ):
                continue
            cx = 0.5 * (exp.bordes_x_mapa[:-1] + exp.bordes_x_mapa[1:])
            cy = 0.5 * (exp.bordes_y_mapa[:-1] + exp.bordes_y_mapa[1:])
            gx, gy = np.meshgrid(cx, cy, indexing="ij")
            mapa_vel = exp.metadatos.get("mapa_velocidad_media")
            vel_flat = (
                mapa_vel.ravel()
                if isinstance(mapa_vel, np.ndarray)
                else np.full(gx.size, np.nan)
            )
            bloques.append(
                pd.DataFrame(
                    {
                        "experimento": exp.nombre,
                        "x_centro_m": gx.ravel(),
                        "y_centro_m": gy.ravel(),
                        "frecuencia_acumulada_obs": exp.mapa_ocupacion.ravel(),
                        "densidad_instantanea_media_pm2": exp.mapa_densidad_media.ravel(),
                        "velocidad_media_celda_ms": vel_flat,
                    }
                )
            )
        return pd.concat(bloques, ignore_index=True) if bloques else pd.DataFrame()

    # ----- construcción de tablas heredadas Lab 1 -----

    def _tabla_individual(
        self, experimentos: list[Experimento]
    ) -> tuple[list[str], list[Fila]]:
        filas = [
            {"experimento": e.nombre, "id_peaton": id_p, **indicadores}
            for e in experimentos
            for id_p, indicadores in e.resultados_individuales.items()
        ]
        base = ("experimento", "id_peaton")
        extras = dict.fromkeys(k for f in filas for k in f if k not in base)
        return [*base, *extras], filas

    def _tabla_por_claves(
        self, experimentos: list[Experimento], claves: tuple[str, ...]
    ) -> tuple[list[str], list[Fila]]:
        filas = [
            {
                "experimento": e.nombre,
                **{k: e.resultados_colectivos.get(k) for k in claves},
            }
            for e in experimentos
        ]
        return ["experimento", *claves], filas

    def _tabla_zonas(
        self, experimentos: list[Experimento]
    ) -> tuple[list[str], list[Fila]]:
        filas: list[Fila] = []
        for experimento in experimentos:
            zonas: dict[str, dict[str, float]] = {}
            for clave, valor in experimento.resultados_colectivos.items():
                coincidencia = PATRON_ZONA.match(clave)
                if coincidencia:
                    zonas.setdefault(coincidencia.group(1), {})[
                        coincidencia.group(2)
                    ] = valor

            velocidades = [
                z["velocidad_media"]
                for z in zonas.values()
                if z.get("velocidad_media", 0.0) > 0
            ]
            referencia = sum(velocidades) / len(velocidades) if velocidades else 0.0

            filas.extend(
                {
                    "experimento": experimento.nombre,
                    "zona": nombre,
                    "peatones": datos.get("peatones"),
                    "velocidad_media": datos.get("velocidad_media"),
                    "tiempo_medio": datos.get("tiempo_medio"),
                    "velocidad_relativa": (
                        datos.get("velocidad_media", 0.0) / referencia
                        if referencia > 0
                        else None
                    ),
                }
                for nombre, datos in zonas.items()
            )
        columnas = [
            "experimento",
            "zona",
            "peatones",
            "velocidad_media",
            "tiempo_medio",
            "velocidad_relativa",
        ]
        return columnas, filas

    def _escribir_csv(
        self, ruta: Path, columnas: list[str], filas: list[Fila]
    ) -> None:
        with ruta.open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(
                archivo,
                fieldnames=columnas,
                restval="",
                extrasaction="ignore",
                lineterminator="\n",
            )
            escritor.writeheader()
            escritor.writerows(filas)

    def _escribir_json(self, ruta: Path, datos: dict[str, Any]) -> None:
        with ruta.open("w", encoding="utf-8") as archivo:
            json.dump(datos, archivo, indent=2, ensure_ascii=False)
