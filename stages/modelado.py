"""Etapa de cálculo de vecinos cercanos (K=10) y modelado matemático con SciPy (Sección 7)."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class ModeladoMatematico(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):
    """Calcula s_10 mediante cKDTree y ajusta/evalúa los modelos Lineal y de Weidmann."""

    K_VECINOS: int = 10
    FRACCION_TRAIN_TEMPORAL: float = 0.75
    RAPIDEZ_MAXIMA_FISICA_MS: float = 5.0
    COTAS_LINEAL: tuple[list[float], list[float]] = ([-2.0, -2.0], [5.0, 5.0])
    COTAS_WEIDMANN: tuple[list[float], list[float]] = ([0.5, 0.1, 0.1], [2.5, 5.0, 1.0])
    TOLERANCIA_COTA_RELATIVA: float = 1e-3

    # --- Definición matemática de los modelos (Secciones 7.2 y 7.3) ---

    @staticmethod
    def modelo_lineal(s: np.ndarray, a: float, b: float) -> np.ndarray:
        """Modelo lineal de referencia: v(s) = a + b * s."""
        return a + b * s

    @staticmethod
    def modelo_weidmann(s: np.ndarray, v0: float, T: float, l: float) -> np.ndarray:
        """Modelo fundamental de Weidmann: v(s) = v0 * (1 - exp((l - s) / (v0 * T)))."""
        exponente = np.clip((l - s) / (v0 * T), -50.0, 50.0)
        return v0 * (1.0 - np.exp(exponente))

    def ejecutar(
        self,
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
    ) -> ResultadoAnalisis:
        """Ejecuta vecinos cercanos, ajuste global/por experimento y validación fuera de muestra."""
        experimentos = [e for e in resultados.experimentos if not e.df_observaciones.empty]
        if not experimentos:
            return resultados

        # 1. Calcular s_10 por frame y experimento respetando geometría del corredor
        bloques_s10: list[pd.DataFrame] = []
        for exp in experimentos:
            df_s10_exp = self._calcular_espaciamiento_experimento(exp, contexto)
            if not df_s10_exp.empty:
                bloques_s10.append(df_s10_exp)

        if not bloques_s10:
            return resultados

        df_espaciamiento = pd.concat(bloques_s10, ignore_index=True)
        resultados.df_espaciamiento = df_espaciamiento

        # 2. Ajuste sobre el conjunto consolidado (Global) y por cada experimento
        filas_parametros: list[dict[str, Any]] = []
        filas_metricas: list[dict[str, Any]] = []
        filas_validacion_exp: list[dict[str, Any]] = []

        # 2A. Ajuste Global (todos los experimentos consolidados)
        res_global = self._ajustar_y_evaluar_bloque(
            df_bloque=df_espaciamiento,
            alcance="GLOBAL",
            experimentos=experimentos,
        )
        filas_parametros.extend(res_global["parametros"])
        filas_metricas.extend(res_global["metricas"])

        # 2B. Ajuste por experimento individual (con validación temporal contigua 75/25)
        for exp in experimentos:
            sub = df_espaciamiento.loc[df_espaciamiento["experimento"] == exp.nombre].copy()
            if len(sub) < 30:
                continue
            res_exp = self._ajustar_y_evaluar_bloque(
                df_bloque=sub,
                alcance=exp.nombre,
                experimentos=None,
            )
            filas_parametros.extend(res_exp["parametros"])
            filas_metricas.extend(res_exp["metricas"])

        # 2C. Validación cruzada entre experimentos independientes (Leave-One-Experiment-Out)
        if len(experimentos) >= 3:
            filas_validacion_exp = self._validacion_experimentos_independientes(
                df_espaciamiento, experimentos
            )

        # 3. Guardar predicciones y residuos en df_espaciamiento usando el ajuste global
        s_all = df_espaciamiento["s_10_m"].to_numpy(dtype=np.float64)
        v_all = df_espaciamiento["rapidez_ms"].to_numpy(dtype=np.float64)

        p_lin = res_global["popt_lineal"]
        p_wei = res_global["popt_weidmann"]

        v_pred_lin = self.modelo_lineal(s_all, *p_lin)
        v_pred_wei = self.modelo_weidmann(s_all, *p_wei)

        df_espaciamiento["v_pred_lineal_ms"] = v_pred_lin
        df_espaciamiento["residuo_lineal_ms"] = v_all - v_pred_lin
        df_espaciamiento["v_pred_weidmann_ms"] = v_pred_wei
        df_espaciamiento["residuo_weidmann_ms"] = v_all - v_pred_wei

        # Guardar summary de s_10 por experimento en resultados_colectivos para comparación transversal
        for exp in experimentos:
            sub_e = df_espaciamiento.loc[df_espaciamiento["experimento"] == exp.nombre]
            if not sub_e.empty:
                exp.resultados_colectivos["s10_medio_m"] = float(sub_e["s_10_m"].mean())
                exp.resultados_colectivos["s10_mediana_m"] = float(sub_e["s_10_m"].median())
                exp.resultados_colectivos["s10_std_m"] = float(sub_e["s_10_m"].std())

        self._integrar_en_comparacion(
            resultados, df_espaciamiento, filas_parametros, filas_metricas, filas_validacion_exp
        )

        resultados.resultados_modelos = {
            "df_parametros": pd.DataFrame(filas_parametros),
            "df_metricas": pd.DataFrame(filas_metricas),
            "df_validacion_experimentos": pd.DataFrame(filas_validacion_exp),
            "global_lineal": res_global["detalle_lineal"],
            "global_weidmann": res_global["detalle_weidmann"],
            "estrategia_validacion": (
                "Bloques temporales contiguos (primer 75% de frames para ajuste, último 25% "
                "para evaluación sin fuga de pasos consecutivos) + Validación cruzada "
                "Leave-One-Experiment-Out entre ensayos independientes."
            ),
        }
        return resultados

    def _integrar_en_comparacion(
        self,
        resultados: ResultadoAnalisis,
        df_espaciamiento: pd.DataFrame,
        filas_parametros: list[dict[str, Any]],
        filas_metricas: list[dict[str, Any]],
        filas_validacion_exp: list[dict[str, Any]],
    ) -> None:
        resumen = (
            df_espaciamiento.groupby("experimento", sort=False)["s_10_m"]
            .agg(
                s10_medio_m="mean",
                s10_mediana_m="median",
                s10_std_m="std",
                s10_p10_m=lambda x: x.quantile(0.10),
                s10_p90_m=lambda x: x.quantile(0.90),
                n_pares_s10_v="size",
            )
            .reset_index()
        )
        sesgos = (
            df_espaciamiento.groupby("experimento", sort=False)
            .agg(
                rapidez_media_pares_ms=("rapidez_ms", "mean"),
                sesgo_medio_global_lineal_ms=("residuo_lineal_ms", "mean"),
                sesgo_medio_global_weidmann_ms=("residuo_weidmann_ms", "mean"),
            )
            .reset_index()
        )
        resumen = resumen.merge(sesgos, on="experimento", how="left")

        df_met = pd.DataFrame(filas_metricas)
        if not df_met.empty:
            df_met = df_met.loc[df_met["alcance"] != "GLOBAL"]
            for modelo, sufijo in (("Lineal", "lineal"), ("Weidmann", "weidmann")):
                sub = df_met.loc[df_met["modelo"] == modelo].set_index("alcance")
                resumen[f"r2_ajuste_{sufijo}"] = resumen["experimento"].map(
                    sub["r2_ajuste_completo"]
                )
                resumen[f"rmse_test_temporal_{sufijo}"] = resumen["experimento"].map(
                    sub["rmse_test_temporal"]
                )

        df_par = pd.DataFrame(filas_parametros)
        if not df_par.empty:
            wei = df_par.loc[
                (df_par["modelo"] == "Weidmann") & (df_par["alcance"] != "GLOBAL")
            ]
            for nombre in ("v0", "T", "l"):
                sub = wei.loc[wei["parametro"] == nombre].set_index("alcance")
                resumen[f"weidmann_{nombre}"] = resumen["experimento"].map(sub["estimacion"])
            validez = wei.groupby("alcance")["covarianza_valida"].all()
            resumen["weidmann_ajuste_identificable"] = resumen["experimento"].map(validez)

        df_loeo = pd.DataFrame(filas_validacion_exp)
        if not df_loeo.empty:
            sub = df_loeo.set_index("experimento_reservado")
            resumen["rmse_loeo_lineal"] = resumen["experimento"].map(sub["rmse_test_lineal"])
            resumen["rmse_loeo_weidmann"] = resumen["experimento"].map(sub["rmse_test_weidmann"])

        df_comp = resultados.df_comparacion_experimentos
        if df_comp.empty:
            return
        columnas_previas = [c for c in resumen.columns if c != "experimento" and c in df_comp]
        df_comp = df_comp.drop(columns=columnas_previas).merge(
            resumen, on="experimento", how="left"
        )
        resultados.df_comparacion_experimentos = df_comp

        s10 = df_comp["s10_medio_m"].to_numpy(dtype=np.float64)
        vel = df_comp["vel_peaton_media_ms"].to_numpy(dtype=np.float64)
        rho = df_comp["densidad_media_pm2"].to_numpy(dtype=np.float64)
        validos = np.isfinite(s10)
        resultados.comparacion["s10_medio_global_m"] = float(np.nanmean(s10))
        if np.count_nonzero(validos) >= 3:
            resultados.comparacion["correlacion_s10_velocidad_entre_experimentos"] = float(
                np.corrcoef(s10[validos], vel[validos])[0, 1]
            )
            resultados.comparacion["correlacion_s10_densidad_entre_experimentos"] = float(
                np.corrcoef(s10[validos], rho[validos])[0, 1]
            )
            positivos = validos & (rho > 0)
            escala = s10[positivos] * np.sqrt(rho[positivos])
            resultados.comparacion["s10_por_raiz_densidad_media"] = float(np.mean(escala))
            resultados.comparacion["s10_por_raiz_densidad_cv"] = float(
                np.std(escala, ddof=1) / np.mean(escala)
            )
            resultados.comparacion["correlacion_s10_inversa_raiz_densidad"] = float(
                np.corrcoef(s10[positivos], 1.0 / np.sqrt(rho[positivos]))[0, 1]
            )

    # --- Sección 7.1: Vecinos más cercanos (K=10) respetando geometría y bordes ---

    def _calcular_espaciamiento_experimento(
        self,
        experimento: Experimento,
        contexto: ContextoPipeline,
    ) -> pd.DataFrame:
        """
        Calcula s_10 en cada frame usando cKDTree sobre todos los peatones dentro de los
        muros físicos del corredor (y in [0, 5] m) para evitar truncamiento artificial en
        x = +-4 m, y extrae los pares (s_10, v_i) del área central de medición.
        """
        df = experimento.df_observaciones
        # Filtrar dentro de los muros transversales físicos del corredor (sin periodicidad)
        en_corredor_fisico = (df["y"] >= contexto.y_min_area) & (df["y"] <= contexto.y_max_area)
        df_fisico = df.loc[en_corredor_fisico].copy()
        if df_fisico.empty:
            return pd.DataFrame()

        # Ordenar por frame para agrupar vectorizadamente por instante
        df_fisico = df_fisico.sort_values(["frame", "id_peaton"], kind="mergesort").reset_index(
            drop=True
        )
        frames = df_fisico["frame"].to_numpy(dtype=np.int64)
        coords = df_fisico[["x", "y"]].to_numpy(dtype=np.float64)
        en_roi = df_fisico["en_corredor_central"].to_numpy(dtype=bool)
        rapidez = df_fisico["rapidez"].to_numpy(dtype=np.float64)

        n_total = len(df_fisico)
        s10_arr = np.full(n_total, np.nan, dtype=np.float64)
        k_usado_arr = np.zeros(n_total, dtype=np.int64)

        cortes = np.flatnonzero(frames[1:] != frames[:-1]) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [n_total]))

        for ini, fin in zip(inicios, fines):
            n_en_frame = fin - ini
            # Solo consultar cKDTree si hay al menos un peatón en el ROI central y suficientes vecinos
            if n_en_frame < self.K_VECINOS + 1 or not np.any(en_roi[ini:fin]):
                continue

            pts_frame = coords[ini:fin]
            k_consulta = self.K_VECINOS + 1
            arbol = cKDTree(pts_frame)
            distancias, _ = arbol.query(pts_frame, k=k_consulta)

            # La columna 0 es la distancia a sí mismo (0.0); columnas 1..k_consulta-1 son vecinos
            dist_vecinos = distancias[:, 1:]
            s10_arr[ini:fin] = np.mean(dist_vecinos, axis=1)
            k_usado_arr[ini:fin] = k_consulta - 1

        df_fisico["s_10_m"] = s10_arr
        df_fisico["k_vecinos_usados"] = k_usado_arr

        # Propagar s_10 al DataFrame principal del experimento para trazabilidad
        experimento.df_observaciones = experimento.df_observaciones.merge(
            df_fisico[["id_peaton", "frame", "s_10_m", "k_vecinos_usados"]],
            on=["id_peaton", "frame"],
            how="left",
        )

        # Seleccionar pares válidos (s_10, v_i) del mismo peatón e instante en el ROI central
        mask_valido = (
            en_roi
            & np.isfinite(s10_arr)
            & (s10_arr > 0.0)
            & np.isfinite(rapidez)
            & (rapidez >= 0.0)
            & (rapidez <= self.RAPIDEZ_MAXIMA_FISICA_MS)
            & (k_usado_arr == self.K_VECINOS)
        )
        sub_valido = df_fisico.loc[
            mask_valido,
            ["experimento", "id_peaton", "frame", "tiempo_s", "x", "y", "s_10_m", "k_vecinos_usados", "rapidez"],
        ].rename(columns={"rapidez": "rapidez_ms"})

        return sub_valido.reset_index(drop=True)

    # --- Ajuste, métricas, residuos e incertidumbre (Secciones 7.2 - 7.7) ---

    def _ajustar_y_evaluar_bloque(
        self,
        df_bloque: pd.DataFrame,
        alcance: str,
        experimentos: list[Experimento] | None = None,
    ) -> dict[str, Any]:
        """Ajusta Lineal y Weidmann en el conjunto completo y evalúa en bloque temporal reservado."""
        s_full = df_bloque["s_10_m"].to_numpy(dtype=np.float64)
        v_full = df_bloque["rapidez_ms"].to_numpy(dtype=np.float64)

        # Partición sin fuga temporal: primer 75% de frames contiguos por experimento -> train
        df_train, df_test = self._dividir_bloques_temporales(df_bloque)
        s_train = df_train["s_10_m"].to_numpy(dtype=np.float64)
        v_train = df_train["rapidez_ms"].to_numpy(dtype=np.float64)
        s_test = df_test["s_10_m"].to_numpy(dtype=np.float64)
        v_test = df_test["rapidez_ms"].to_numpy(dtype=np.float64)

        # 1) Modelo Lineal
        ajuste_lin_full = self._ajustar_lineal(s_full, v_full)
        ajuste_lin_tr = self._ajustar_lineal(s_train, v_train)

        # 2) Modelo de Weidmann
        ajuste_wei_full = self._ajustar_weidmann(s_full, v_full)
        ajuste_wei_tr = self._ajustar_weidmann(s_train, v_train)

        parametros_rows = []
        metricas_rows = []

        for nombre_modelo, res_full, res_tr, fn_modelo, nombres_p, unidades_p in [
            (
                "Lineal",
                ajuste_lin_full,
                ajuste_lin_tr,
                self.modelo_lineal,
                ["a", "b"],
                ["m/s", "s^-1"],
            ),
            (
                "Weidmann",
                ajuste_wei_full,
                ajuste_wei_tr,
                self.modelo_weidmann,
                ["v0", "T", "l"],
                ["m/s", "s", "m"],
            ),
        ]:
            popt = res_full["popt"]
            se = res_full["se"]
            ic_inf = res_full["ic_inf"]
            ic_sup = res_full["ic_sup"]

            for j, p_nom in enumerate(nombres_p):
                parametros_rows.append(
                    {
                        "alcance": alcance,
                        "modelo": nombre_modelo,
                        "parametro": p_nom,
                        "unidad": unidades_p[j],
                        "estimacion": float(popt[j]),
                        "error_estandar": float(se[j]),
                        "ic95_inferior": float(ic_inf[j]),
                        "ic95_superior": float(ic_sup[j]),
                        "en_cota": bool(res_full["en_cota"][j]),
                        "covarianza_valida": bool(res_full["cov_valida"]),
                        "n_observaciones": int(len(s_full)),
                    }
                )

            # Métricas dentro de muestra (ajuste completo) y fuera de muestra (bloque temporal test)
            v_hat_full = fn_modelo(s_full, *popt)
            m_in = self._calcular_metricas_error(v_full, v_hat_full)

            v_hat_train = fn_modelo(s_train, *res_tr["popt"])
            m_tr = self._calcular_metricas_error(v_train, v_hat_train)

            v_hat_test = fn_modelo(s_test, *res_tr["popt"])
            m_te = self._calcular_metricas_error(v_test, v_hat_test)

            metricas_rows.append(
                {
                    "alcance": alcance,
                    "modelo": nombre_modelo,
                    "n_total": int(len(s_full)),
                    "n_train_temporal": int(len(s_train)),
                    "n_test_temporal": int(len(s_test)),
                    "mse_ajuste_completo": m_in["mse"],
                    "rmse_ajuste_completo": m_in["rmse"],
                    "r2_ajuste_completo": m_in["r2"],
                    "mse_train_temporal": m_tr["mse"],
                    "rmse_train_temporal": m_tr["rmse"],
                    "r2_train_temporal": m_tr["r2"],
                    "mse_test_temporal": m_te["mse"],
                    "rmse_test_temporal": m_te["rmse"],
                    "r2_test_temporal": m_te["r2"],
                }
            )

        return {
            "parametros": parametros_rows,
            "metricas": metricas_rows,
            "popt_lineal": ajuste_lin_full["popt"],
            "popt_weidmann": ajuste_wei_full["popt"],
            "detalle_lineal": ajuste_lin_full,
            "detalle_weidmann": ajuste_wei_full,
        }

    def _ajustar_lineal(self, s: np.ndarray, v: np.ndarray) -> dict[str, Any]:
        """Estima a y b con scipy.optimize.curve_fit y calcula SE e IC 95%."""
        try:
            popt, pcov = curve_fit(
                self.modelo_lineal,
                s,
                v,
                p0=[0.1, 0.5],
                bounds=self.COTAS_LINEAL,
                maxfev=10000,
            )
            return self._extraer_incertidumbre(popt, pcov, self.COTAS_LINEAL)
        except Exception as exc:
            return {
                "popt": np.array([float(np.mean(v)), 0.0]),
                "se": np.array([np.nan, np.nan]),
                "ic_inf": np.array([np.nan, np.nan]),
                "ic_sup": np.array([np.nan, np.nan]),
                "en_cota": np.array([False, False]),
                "cov_valida": False,
                "error": str(exc),
            }

    def _ajustar_weidmann(self, s: np.ndarray, v: np.ndarray) -> dict[str, Any]:
        """Estima v0, T y l con cotas físicas y manejo de errores en curve_fit."""
        v0_init = float(np.clip(np.percentile(v, 95), 0.8, 2.4))
        l_init = float(np.clip(np.percentile(s, 2), 0.15, 0.6))
        p0 = [v0_init, 0.5, l_init]

        try:
            popt, pcov = curve_fit(
                self.modelo_weidmann,
                s,
                v,
                p0=p0,
                bounds=self.COTAS_WEIDMANN,
                maxfev=20000,
            )
            return self._extraer_incertidumbre(popt, pcov, self.COTAS_WEIDMANN)
        except Exception as exc:
            return {
                "popt": np.array(p0, dtype=np.float64),
                "se": np.array([np.nan, np.nan, np.nan]),
                "ic_inf": np.array([np.nan, np.nan, np.nan]),
                "ic_sup": np.array([np.nan, np.nan, np.nan]),
                "en_cota": np.array([False, False, False]),
                "cov_valida": False,
                "error": str(exc),
            }

    def _extraer_incertidumbre(
        self,
        popt: np.ndarray,
        pcov: np.ndarray,
        cotas: tuple[list[float], list[float]],
    ) -> dict[str, Any]:
        """Calcula SE(theta_j) = sqrt(Cov(theta)_jj) e IC_95% = theta_j +- 1.96 * SE(theta_j)."""
        diag = np.diag(pcov) if pcov is not None else np.full_like(popt, np.nan)
        inf = np.asarray(cotas[0], dtype=np.float64)
        sup = np.asarray(cotas[1], dtype=np.float64)
        tol = self.TOLERANCIA_COTA_RELATIVA * (sup - inf)
        en_cota = (np.abs(popt - inf) <= tol) | (np.abs(sup - popt) <= tol)
        cov_valida = bool(
            np.all(np.isfinite(diag)) and np.all(diag >= 0.0) and not np.any(en_cota)
        )
        se = np.sqrt(np.where(np.isfinite(diag) & (diag >= 0.0), diag, np.nan))
        if cov_valida:
            ic_inf = popt - 1.96 * se
            ic_sup = popt + 1.96 * se
        else:
            ic_inf = np.full_like(popt, np.nan)
            ic_sup = np.full_like(popt, np.nan)
        return {
            "popt": popt,
            "pcov": pcov,
            "se": se,
            "ic_inf": ic_inf,
            "ic_sup": ic_sup,
            "en_cota": en_cota,
            "cov_valida": cov_valida,
        }

    @staticmethod
    def _calcular_metricas_error(y_obs: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        """Calcula MSE, RMSE y R^2 (solo cuando existe variabilidad suficiente)."""
        residuos = y_obs - y_pred
        mse = float(np.mean(residuos**2))
        rmse = float(np.sqrt(mse))
        ss_res = float(np.sum(residuos**2))
        ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
        return {"mse": mse, "rmse": rmse, "r2": r2}

    def _dividir_bloques_temporales(
        self, df_bloque: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Divide cada experimento en dos bloques temporales contiguos (75% inicial vs 25% final)
        evitando mezclar observaciones consecutivas de una misma trayectoria.
        """
        trains: list[pd.DataFrame] = []
        tests: list[pd.DataFrame] = []

        for _, g in df_bloque.groupby("experimento", sort=False):
            f_min = int(g["frame"].min())
            f_max = int(g["frame"].max())
            f_corte = f_min + int(self.FRACCION_TRAIN_TEMPORAL * (f_max - f_min))
            trains.append(g.loc[g["frame"] <= f_corte])
            tests.append(g.loc[g["frame"] > f_corte])

        return pd.concat(trains, ignore_index=True), pd.concat(tests, ignore_index=True)

    def _validacion_experimentos_independientes(
        self,
        df_espaciamiento: pd.DataFrame,
        experimentos: list[Experimento],
    ) -> list[dict[str, Any]]:
        """Validación cruzada dejando fuera un experimento completo cada vez (LOEO)."""
        filas: list[dict[str, Any]] = []
        for exp in experimentos:
            nombre_test = exp.nombre
            df_tr = df_espaciamiento.loc[df_espaciamiento["experimento"] != nombre_test]
            df_te = df_espaciamiento.loc[df_espaciamiento["experimento"] == nombre_test]
            if df_tr.empty or df_te.empty:
                continue

            s_tr = df_tr["s_10_m"].to_numpy(dtype=np.float64)
            v_tr = df_tr["rapidez_ms"].to_numpy(dtype=np.float64)
            s_te = df_te["s_10_m"].to_numpy(dtype=np.float64)
            v_te = df_te["rapidez_ms"].to_numpy(dtype=np.float64)

            aj_lin = self._ajustar_lineal(s_tr, v_tr)
            aj_wei = self._ajustar_weidmann(s_tr, v_tr)

            m_lin = self._calcular_metricas_error(v_te, self.modelo_lineal(s_te, *aj_lin["popt"]))
            m_wei = self._calcular_metricas_error(v_te, self.modelo_weidmann(s_te, *aj_wei["popt"]))

            filas.append(
                {
                    "experimento_reservado": nombre_test,
                    "n_observaciones_test": int(len(s_te)),
                    "mse_test_lineal": m_lin["mse"],
                    "rmse_test_lineal": m_lin["rmse"],
                    "mse_test_weidmann": m_wei["mse"],
                    "rmse_test_weidmann": m_wei["rmse"],
                    "mejora_rmse_weidmann_pct": (
                        100.0 * (m_lin["rmse"] - m_wei["rmse"]) / m_lin["rmse"]
                        if m_lin["rmse"] > 0
                        else 0.0
                    ),
                }
            )
        return filas