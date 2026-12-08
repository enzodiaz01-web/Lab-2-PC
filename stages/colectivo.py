"""Etapa de síntesis y comparación cuantitativa entre experimentos mediante Pandas y NumPy."""

from typing import Any

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

MIN_EXPERIMENTOS_CORRELACION = 3


def _pearson_seguro(xs: np.ndarray, ys: np.ndarray) -> float:
    """Calcula el coeficiente de correlación de Pearson evitando divisiones por cero."""
    if xs.size < MIN_EXPERIMENTOS_CORRELACION or ys.size < MIN_EXPERIMENTOS_CORRELACION:
        return 0.0
    if np.std(xs) <= 0.0 or np.std(ys) <= 0.0:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def _pendiente_segura(xs: np.ndarray, ys: np.ndarray) -> float:
    """Pendiente de mínimos cuadrados y = a + b*x."""
    if xs.size < MIN_EXPERIMENTOS_CORRELACION:
        return 0.0
    var_x = float(np.sum((xs - np.mean(xs)) ** 2))
    if var_x <= 0.0:
        return 0.0
    return float(np.sum((xs - np.mean(xs)) * (ys - np.mean(ys))) / var_x)


class ComparacionExperimentos(EtapaPipeline[list[Experimento], ResultadoAnalisis]):
    """Consolida indicadores individuales/colectivos y construye tablas comparativas."""

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> ResultadoAnalisis:
        """Resume cada experimento y construye las tablas comparativas globales."""
        filas_estadisticos: list[dict[str, Any]] = []
        filas_atipicos: list[dict[str, Any]] = []
        filas_comparacion: list[dict[str, Any]] = []

        for exp in experimentos:
            resumen_exp = self._resumir_experimento(exp)
            exp.resultados_colectivos.update(resumen_exp)

            for unidad, stats in exp.estadisticos_velocidad.items():
                filas_estadisticos.append(
                    {
                        "experimento": exp.nombre,
                        "unidad_analisis": unidad,
                        **stats,
                    }
                )

            if "resumen_atipicos_iqr" in exp.metadatos:
                filas_atipicos.append(exp.metadatos["resumen_atipicos_iqr"])

            filas_comparacion.append(self._construir_fila_comparativa(exp))

        df_benchmark = (
            experimentos[0].metadatos.get("df_benchmark_global", pd.DataFrame())
            if experimentos
            else pd.DataFrame()
        )
        df_estadisticos = pd.DataFrame(filas_estadisticos)
        df_atipicos = pd.DataFrame(filas_atipicos)
        df_comparacion = pd.DataFrame(filas_comparacion)

        comparacion_global = self._comparar_global(experimentos, df_comparacion)

        return ResultadoAnalisis(
            experimentos=experimentos,
            comparacion=comparacion_global,
            df_benchmark=df_benchmark,
            df_estadisticos=df_estadisticos,
            df_atipicos=df_atipicos,
            df_comparacion_experimentos=df_comparacion,
        )

    def _resumir_experimento(self, experimento: Experimento) -> dict[str, float]:
        """Resume métricas globales del experimento a partir de DataFrames validados."""
        df_p = experimento.df_peatones
        if df_p.empty:
            return {
                "num_peatones": 0.0,
                "velocidad_media": 0.0,
                "distancia_media": 0.0,
                "tiempo_medio": 0.0,
                "eficiencia_media": 0.0,
                "porcentaje_detenido_medio": 0.0,
                "flujo_especifico_teorico": 0.0,
            }

        velocidad_media = float(df_p["velocidad_media"].mean())
        densidad_media = float(experimento.resultados_colectivos.get("densidad_media", 0.0))
        vel_area = float(
            experimento.resultados_colectivos.get("velocidad_media_area", velocidad_media)
        )

        return {
            "num_peatones": float(len(df_p)),
            "velocidad_media": velocidad_media,
            "distancia_media": float(df_p["distancia_total"].mean()),
            "tiempo_medio": float(df_p["tiempo_total"].mean()),
            "eficiencia_media": float(df_p["eficiencia"].mean()),
            "porcentaje_detenido_medio": float(df_p["porcentaje_detenido"].mean()),
            # Relación fundamental macroscópica \bar{\rho} * \bar{v}_{peatón} (compatibilidad Lab 1)
            "flujo_especifico_teorico": densidad_media * velocidad_media,
            # Relación fundamental evaluada en condiciones espaciales compatibles (\bar{\rho}_{ROI} * \bar{v}_{ROI})
            "flujo_especifico_roi_macro": densidad_media * vel_area,
        }

    def _construir_fila_comparativa(self, exp: Experimento) -> dict[str, Any]:
        rc = exp.resultados_colectivos
        st_inst = exp.estadisticos_velocidad.get("instantanea", {})
        st_peat = exp.estadisticos_velocidad.get("por_peaton", {})
        flujo_esp_cruce = float(rc.get("flujo_especifico", 0.0))
        flujo_q_medio = float(rc.get("flujo_especifico_q_medio", 0.0))
        diff_rel_flujo_pct = (
            ((flujo_q_medio - flujo_esp_cruce) / flujo_esp_cruce * 100.0)
            if flujo_esp_cruce > 0
            else 0.0
        )

        return {
            "experimento": exp.nombre,
            "fps_usado": rc.get("fps_usado", 16.0),
            "sentido_marcha": exp.metadatos.get("sentido_marcha", ""),
            "b1_entrada_m": exp.metadatos.get("b1_m"),
            "b2_salida_m": exp.metadatos.get("b2_m"),
            "num_peatones": rc.get("num_peatones", 0.0),
            "n_observaciones": float(len(exp.df_observaciones)),
            "rapidez_inst_media_ms": st_inst.get("media", 0.0),
            "rapidez_inst_mediana_ms": st_inst.get("mediana", 0.0),
            "rapidez_inst_std_ms": st_inst.get("desviacion_estandar", 0.0),
            "rapidez_inst_iqr_ms": st_inst.get("iqr", 0.0),
            "rapidez_inst_p10_ms": st_inst.get("p10", 0.0),
            "rapidez_inst_p90_ms": st_inst.get("p90", 0.0),
            "vel_peaton_media_ms": st_peat.get("media", 0.0),
            "vel_peaton_mediana_ms": st_peat.get("mediana", 0.0),
            "vel_peaton_iqr_ms": st_peat.get("iqr", 0.0),
            "pct_atipicos_iqr": st_inst.get("pct_atipicos", 0.0),
            "densidad_media_pm2": rc.get("densidad_media", 0.0),
            "densidad_maxima_pm2": rc.get("densidad_maxima", 0.0),
            "densidad_max_celda_pm2": rc.get("densidad_max_celda_pm2", 0.0),
            "flujo_cruce_J_ps": rc.get("flujo_peatonal", 0.0),
            "flujo_especifico_cruce_Js_pms": flujo_esp_cruce,
            "flujo_especifico_fundamental_q_pms": flujo_q_medio,
            "flujo_especifico_teorico_global_pms": rc.get("flujo_especifico_teorico", 0.0),
            "diferencia_q_vs_Js_pct": diff_rel_flujo_pct,
            "eficiencia_media": rc.get("eficiencia_media", 0.0),
            "porcentaje_detenido_medio": rc.get("porcentaje_detenido_medio", 0.0),
            "tiempo_medio_transito_s": rc.get("tiempo_medio", 0.0),
            "corr_temporal_rho_vel": rc.get("correlacion_densidad_velocidad", 0.0),
            "corr_espacial_rho_vel": rc.get("correlacion_espacial_ocupacion_velocidad", 0.0),
        }

    def _comparar_global(
        self,
        experimentos: list[Experimento],
        df_comp: pd.DataFrame,
    ) -> dict[str, Any]:
        if not experimentos or df_comp.empty:
            return {"num_experimentos": 0}

        densidades = df_comp["densidad_media_pm2"].to_numpy(dtype=np.float64)
        velocidades = df_comp["vel_peaton_media_ms"].to_numpy(dtype=np.float64)
        velocidades_inst = df_comp["rapidez_inst_media_ms"].to_numpy(dtype=np.float64)
        flujos = df_comp["flujo_cruce_J_ps"].to_numpy(dtype=np.float64)
        flujos_q = df_comp["flujo_especifico_fundamental_q_pms"].to_numpy(dtype=np.float64)
        flujos_js = df_comp["flujo_especifico_cruce_Js_pms"].to_numpy(dtype=np.float64)

        idx_mas_denso = int(np.argmax(densidades))
        idx_mas_lento = int(np.argmin(velocidades))
        idx_max_flujo = int(np.argmax(flujos))

        return {
            "num_experimentos": len(experimentos),
            "num_peatones_total": float(df_comp["num_peatones"].sum()),
            "num_observaciones_validadas_total": int(df_comp["n_observaciones"].sum()),
            "velocidad_media_global": float(np.mean(velocidades)),
            "rapidez_instantanea_media_global": float(np.mean(velocidades_inst)),
            "densidad_media_global": float(np.mean(densidades)),
            "flujo_medio_global": float(np.mean(flujos)),
            "correlacion_densidad_velocidad_entre_experimentos": _pearson_seguro(
                densidades, velocidades
            ),
            "correlacion_densidad_rapidez_inst_entre_experimentos": _pearson_seguro(
                densidades, velocidades_inst
            ),
            "pendiente_velocidad_vs_densidad": _pendiente_segura(densidades, velocidades),
            "correlacion_densidad_flujo_entre_experimentos": _pearson_seguro(densidades, flujos),
            "correlacion_Js_vs_q_fundamental": _pearson_seguro(flujos_js, flujos_q),
            "indice_experimento_mas_denso": float(idx_mas_denso),
            "experimento_mas_denso": experimentos[idx_mas_denso].nombre,
            "indice_experimento_mas_lento": float(idx_mas_lento),
            "experimento_mas_lento": experimentos[idx_mas_lento].nombre,
            "experimento_mayor_flujo": experimentos[idx_max_flujo].nombre,
        }
