"""Etapa de estadística descriptiva, detección de valores atípicos (IQR) y suavizado temporal."""

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisEstadistico(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula estadísticos descriptivos, valores atípicos IQR y media móvil por trayectoria."""

    UMBRAL_MARCHA_LEGITIMA_MS: float = 2.5
    UMBRAL_ERROR_MEDICION_MS: float = 5.0

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Ejecuta estadística descriptiva, clasificación IQR y suavizado por trayectoria."""
        for experimento in experimentos:
            if experimento.df_observaciones.empty:
                continue

            # 1. Estadística descriptiva en dos unidades de análisis:
            #    (a) rapidez instantánea por paso v_i
            #    (b) velocidad media por peatón \bar{v}_p
            rapidez_inst = experimento.df_observaciones["rapidez"].dropna().to_numpy(dtype=np.float64)
            vel_peaton = (
                experimento.df_peatones["velocidad_media"].dropna().to_numpy(dtype=np.float64)
                if not experimento.df_peatones.empty
                else np.array([], dtype=np.float64)
            )

            stats_inst = self._calcular_estadisticos_vector(
                rapidez_inst, contexto.multiplicador_iqr
            )
            stats_peaton = self._calcular_estadisticos_vector(
                vel_peaton, contexto.multiplicador_iqr
            )
            experimento.estadisticos_velocidad = {
                "instantanea": stats_inst,
                "por_peaton": stats_peaton,
            }

            # 2. Identificación y clasificación física de valores atípicos mediante IQR (sin eliminarlos)
            self._identificar_y_clasificar_atipicos(experimento, stats_inst)

            # 3. Suavizado temporal mediante media móvil causal respetando separación peatón/experimento
            self._aplicar_media_movil_por_trayectoria(
                experimento, ventana_k=contexto.ventana_suavizado
            )

            # Actualizar resumen colectivo con métricas estadísticas principales
            experimento.resultados_colectivos.update(
                {
                    "rapidez_inst_media": stats_inst["media"],
                    "rapidez_inst_mediana": stats_inst["mediana"],
                    "rapidez_inst_std": stats_inst["desviacion_estandar"],
                    "rapidez_inst_iqr": stats_inst["iqr"],
                    "rapidez_inst_p10": stats_inst["p10"],
                    "rapidez_inst_p90": stats_inst["p90"],
                    "atipicos_iqr_cantidad": stats_inst["n_atipicos"],
                    "atipicos_iqr_porcentaje": stats_inst["pct_atipicos"],
                    "vel_peaton_mediana": stats_peaton["mediana"],
                    "vel_peaton_std": stats_peaton["desviacion_estandar"],
                    "vel_peaton_iqr": stats_peaton["iqr"],
                }
            )

        return experimentos

    @staticmethod
    def _calcular_estadisticos_vector(
        valores: np.ndarray,
        mult_iqr: float = 1.5,
    ) -> dict[str, float]:
        """Calcula todos los indicadores descriptivos exigidos en la Sección 5.4 y 5.5."""
        if valores.size == 0:
            return {
                "n": 0.0,
                "media": 0.0,
                "mediana": 0.0,
                "minimo": 0.0,
                "maximo": 0.0,
                "varianza": 0.0,
                "desviacion_estandar": 0.0,
                "q1": 0.0,
                "q3": 0.0,
                "iqr": 0.0,
                "p10": 0.0,
                "p90": 0.0,
                "limite_inferior_iqr": 0.0,
                "limite_superior_iqr": 0.0,
                "n_atipicos_bajos": 0.0,
                "n_atipicos_altos": 0.0,
                "n_atipicos": 0.0,
                "pct_atipicos": 0.0,
            }

        p10, q1, mediana, q3, p90 = np.percentile(valores, [10.0, 25.0, 50.0, 75.0, 90.0])
        iqr = float(q3 - q1)
        lim_inf = float(q1 - mult_iqr * iqr)
        lim_sup = float(q3 + mult_iqr * iqr)

        n_bajos = int(np.sum(valores < lim_inf))
        n_altos = int(np.sum(valores > lim_sup))
        n_atip = n_bajos + n_altos
        ddof = 1 if valores.size > 1 else 0

        return {
            "n": float(valores.size),
            "media": float(np.mean(valores)),
            "mediana": float(mediana),
            "minimo": float(np.min(valores)),
            "maximo": float(np.max(valores)),
            "varianza": float(np.var(valores, ddof=ddof)),
            "desviacion_estandar": float(np.std(valores, ddof=ddof)),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": iqr,
            "p10": float(p10),
            "p90": float(p90),
            "limite_inferior_iqr": lim_inf,
            "limite_superior_iqr": lim_sup,
            "n_atipicos_bajos": float(n_bajos),
            "n_atipicos_altos": float(n_altos),
            "n_atipicos": float(n_atip),
            "pct_atipicos": float(n_atip / valores.size * 100.0),
        }

    def _identificar_y_clasificar_atipicos(
        self,
        experimento: Experimento,
        stats_inst: dict[str, float],
    ) -> None:
        """Marca y clasifica observaciones atípicas según IQR sin eliminarlas del dataset."""
        df = experimento.df_observaciones
        v = df["rapidez"].to_numpy(dtype=np.float64)

        lim_inf = stats_inst["limite_inferior_iqr"]
        lim_sup = stats_inst["limite_superior_iqr"]

        valido = np.isfinite(v)
        es_bajo = valido & (v < lim_inf)
        es_alto = valido & (v > lim_sup)
        es_atipico = es_bajo | es_alto

        # Clasificación física en las 3 categorías exigidas por la Sección 5.5 (sin eliminarlos):
        # 1) Comportamientos legítimos: frenado/detención (v < Q1 - 1.5*IQR) o caminata normal/rápida
        #    (Q3 + 1.5*IQR < v <= 2.5 m/s, frecuente al salir de cuellos de botella en congestión).
        # 2) Movimientos excepcionales (2.5 < v <= 5.0 m/s): trote puntual o cabeceo pronunciado.
        # 3) Errores de medición óptica (v > 5.0 m/s): saltos de tracking PeTrack físicamente imposibles.
        es_alto_legitimo = es_alto & (v <= self.UMBRAL_MARCHA_LEGITIMA_MS)
        es_alto_excepcional = (
            es_alto & (v > self.UMBRAL_MARCHA_LEGITIMA_MS) & (v <= self.UMBRAL_ERROR_MEDICION_MS)
        )
        es_error_medicion = es_alto & (v > self.UMBRAL_ERROR_MEDICION_MS)

        df["es_atipico_iqr"] = es_atipico

        # Contabilizar atípicos por peatón en df_peatones
        if not experimento.df_peatones.empty:
            atip_por_peaton = (
                df.groupby("id_peaton", sort=False)["es_atipico_iqr"]
                .sum()
                .astype(np.int64)
                .rename("n_atipicos_iqr")
            )
            experimento.df_peatones = experimento.df_peatones.merge(
                atip_por_peaton, on="id_peaton", how="left"
            )
            experimento.df_peatones["n_atipicos_iqr"] = (
                experimento.df_peatones["n_atipicos_iqr"].fillna(0).astype(np.int64)
            )
            agg_vel = (
                df.dropna(subset=["rapidez"])
                .groupby("id_peaton", sort=False)["rapidez"]
                .agg(
                    rapidez_mediana="median",
                    rapidez_std="std",
                    rapidez_iqr=lambda s: float(np.percentile(s, 75) - np.percentile(s, 25)),
                )
                .fillna(0.0)
            )
            experimento.df_peatones = experimento.df_peatones.merge(
                agg_vel, on="id_peaton", how="left"
            ).fillna({"rapidez_mediana": 0.0, "rapidez_std": 0.0, "rapidez_iqr": 0.0})

        experimento.metadatos["resumen_atipicos_iqr"] = {
            "experimento": experimento.nombre,
            "n_velocidades_evaluadas": int(np.sum(valido)),
            "q1_ms": round(stats_inst["q1"], 4),
            "q3_ms": round(stats_inst["q3"], 4),
            "iqr_ms": round(stats_inst["iqr"], 4),
            "limite_inferior_ms": round(lim_inf, 4),
            "limite_superior_ms": round(lim_sup, 4),
            "total_atipicos": int(np.sum(es_atipico)),
            "pct_atipicos": round(stats_inst["pct_atipicos"], 4),
            "comportamiento_legitimo_bajo": int(np.sum(es_bajo)),
            "comportamiento_legitimo_alto": int(np.sum(es_alto_legitimo)),
            "movimiento_excepcional_2a5_ms": int(np.sum(es_alto_excepcional)),
            "error_medicion_optica_mayor5_ms": int(np.sum(es_error_medicion)),
            "rapidez_maxima_observada_ms": round(stats_inst["maximo"], 4),
        }

    @staticmethod
    def media_movil_por_trayectoria(
        df: pd.DataFrame,
        ventana_k: int,
        columna: str = "rapidez",
    ) -> np.ndarray:
        """
        Calcula la media móvil causal \\bar{v}_i = (1/k) \\sum_{j=0}^{k-1} v_{i-j}
        de forma vectorizada con NumPy respetando estrictamente la separación por peatón.
        """
        valores = df[columna].to_numpy(dtype=np.float64)
        n = len(valores)
        if ventana_k <= 1 or n == 0:
            return valores.copy()
        if n < ventana_k:
            return np.full(n, np.nan, dtype=np.float64)

        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        ventanas = np.lib.stride_tricks.sliding_window_view(valores, window_shape=ventana_k)
        medias = np.mean(ventanas, axis=1)
        # Como df está ordenado por (id_peaton, frame), comparar extremos garantiza mismo peatón
        mismo_peaton = ids[ventana_k - 1 :] == ids[: n - ventana_k + 1]

        salida = np.full(n, np.nan, dtype=np.float64)
        salida[ventana_k - 1 :] = np.where(mismo_peaton, medias, np.nan)
        return salida

    def _aplicar_media_movil_por_trayectoria(
        self,
        experimento: Experimento,
        ventana_k: int,
    ) -> None:
        df = experimento.df_observaciones
        df["rapidez_suavizada"] = self.media_movil_por_trayectoria(
            df, ventana_k=ventana_k, columna="rapidez"
        )

        # Cuantificar reducción de fluctuación de alta frecuencia (desviación estándar intra-peatón)
        validos_ambos = df.dropna(subset=["rapidez", "rapidez_suavizada"])
        if not validos_ambos.empty:
            std_orig = float(validos_ambos.groupby("id_peaton")["rapidez"].std().mean())
            std_suav = float(validos_ambos.groupby("id_peaton")["rapidez_suavizada"].std().mean())
            reduccion_pct = ((std_orig - std_suav) / std_orig * 100.0) if std_orig > 0 else 0.0
        else:
            std_orig, std_suav, reduccion_pct = 0.0, 0.0, 0.0

        experimento.resultados_colectivos["suavizado_ventana_k"] = float(ventana_k)
        experimento.resultados_colectivos["std_intratrayectoria_original"] = std_orig
        experimento.resultados_colectivos["std_intratrayectoria_suavizada"] = std_suav
        experimento.resultados_colectivos["reduccion_ruido_suavizado_pct"] = reduccion_pct
