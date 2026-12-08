"""Etapa de análisis espacial (mapas de calor 2D), densidad, flujo de cruce y relación fundamental."""

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisEspacial(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula agregaciones espaciales con NumPy, series temporales de densidad y flujo peatonal."""

    ZONAS: dict[str, tuple[float, float]] = {
        "zona_1_entrada": (2.0, 4.0),
        "zona_2_centro_der": (0.0, 2.0),
        "zona_3_centro_izq": (-2.0, 0.0),
        "zona_4_salida": (-4.0, -2.0),
    }

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Ejecuta los análisis zonales, grillas 2D, densidad y flujo por experimento."""
        for experimento in experimentos:
            if experimento.df_observaciones.empty:
                continue

            fps = float(
                contexto.fps
                if (contexto.fps is not None and contexto.fps > 0)
                else experimento.resultados_colectivos.get("fps_usado", contexto.fps_por_defecto)
            )
            experimento.resultados_colectivos["fps_usado"] = fps

            res_zonas = self._analizar_zonas(experimento, contexto)
            res_mapas = self._calcular_mapas_espaciales(experimento, contexto)
            res_densidad = self._calcular_densidad_y_relacion_fundamental(experimento, contexto)
            res_flujo = self._calcular_flujo_cruce(experimento, fps, contexto)

            experimento.resultados_colectivos.update(res_zonas)
            experimento.resultados_colectivos.update(res_mapas)
            experimento.resultados_colectivos.update(res_densidad)
            experimento.resultados_colectivos.update(res_flujo)

        return experimentos

    def _analizar_zonas(
        self,
        experimento: Experimento,
        contexto: ContextoPipeline,
    ) -> dict[str, float]:
        """Evalúa ocupación, velocidad media y tiempo medio de permanencia en las 4 subzonas."""
        df = experimento.df_observaciones
        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        xs = df["x"].to_numpy(dtype=np.float64)
        dt = df["dt"].to_numpy(dtype=np.float64)
        rapidez = df["rapidez"].to_numpy(dtype=np.float64)

        # En Lab 1 cada paso (p_{i-1} -> p_i) se asigna según la posición destino p_i (xs[1:])
        paso_valido = (ids[1:] == ids[:-1]) & np.isfinite(rapidez[:-1]) & np.isfinite(dt[:-1])
        id_paso = ids[1:][paso_valido]
        x_destino = xs[1:][paso_valido]
        dt_paso = dt[:-1][paso_valido]
        v_paso = rapidez[:-1][paso_valido]

        df_pasos = pd.DataFrame(
            {
                "id_peaton": id_paso,
                "x_destino": x_destino,
                "dt": dt_paso,
                "rapidez": v_paso,
            }
        )

        resultados_zonas: dict[str, float] = {}
        for nombre_zona, (x_min, x_max) in self.ZONAS.items():
            if x_max == contexto.x_max_area:
                mask = (df_pasos["x_destino"] >= x_min) & (df_pasos["x_destino"] <= x_max)
            else:
                mask = (df_pasos["x_destino"] >= x_min) & (df_pasos["x_destino"] < x_max)

            sub = df_pasos.loc[mask]
            if sub.empty:
                cant_peatones = 0.0
                vel_media = 0.0
                tiempo_medio = 0.0
            else:
                tiempos_p = sub.groupby("id_peaton")["dt"].sum()
                cant_peatones = float(len(tiempos_p))
                vel_media = float(sub["rapidez"].mean())
                tiempo_medio = float(tiempos_p.mean())

            resultados_zonas[f"{nombre_zona}_peatones"] = cant_peatones
            resultados_zonas[f"{nombre_zona}_velocidad_media"] = vel_media
            resultados_zonas[f"{nombre_zona}_tiempo_medio"] = tiempo_medio

        return resultados_zonas

    def _calcular_mapas_espaciales(
        self,
        experimento: Experimento,
        contexto: ContextoPipeline,
    ) -> dict[str, float]:
        """
        Divide el espacio experimental en una cuadrícula 2D usando NumPy (Sección 6.1),
        distinguiendo entre:
          1) Frecuencia acumulada de observaciones por celda (conteo total).
          2) Densidad instantánea media de peatones por celda (peatones/m^2).
        """
        df = experimento.df_observaciones
        sub_roi = df.loc[df["en_corredor_central"]]

        bordes_x = np.linspace(contexto.x_min_area, contexto.x_max_area, contexto.bins_x + 1)
        bordes_y = np.linspace(contexto.y_min_area, contexto.y_max_area, contexto.bins_y + 1)
        dx_celda = (contexto.x_max_area - contexto.x_min_area) / contexto.bins_x
        dy_celda = (contexto.y_max_area - contexto.y_min_area) / contexto.bins_y
        area_celda = dx_celda * dy_celda

        if sub_roi.empty:
            ceros = np.zeros((contexto.bins_x, contexto.bins_y), dtype=np.float64)
            experimento.mapa_ocupacion = ceros
            experimento.mapa_densidad_media = ceros.copy()
            experimento.bordes_x_mapa = bordes_x
            experimento.bordes_y_mapa = bordes_y
            return {
                "area_celda_m2": area_celda,
                "ocupacion_max_celda_obs": 0.0,
                "densidad_max_celda_pm2": 0.0,
                "correlacion_espacial_ocupacion_velocidad": 0.0,
            }

        xs = sub_roi["x"].to_numpy(dtype=np.float64)
        ys = sub_roi["y"].to_numpy(dtype=np.float64)
        n_frames_activos = max(1, int(sub_roi["frame"].nunique()))

        # 1. Frecuencia acumulada de observaciones en cada celda
        ocupacion, _, _ = np.histogram2d(xs, ys, bins=[bordes_x, bordes_y])

        # 2. Densidad instantánea media de peatones en cada celda:
        #    \bar{\rho}_{i,j} = N_{obs}(i,j) / (N_{frames_activos} * A_{celda})  [peatones / m^2]
        densidad_celda = ocupacion / (n_frames_activos * area_celda)

        # 3. Campo espacial de rapidez media por celda para relacionar ocupación con velocidad
        sub_vel = sub_roi.dropna(subset=["rapidez"])
        if not sub_vel.empty:
            xv = sub_vel["x"].to_numpy(dtype=np.float64)
            yv = sub_vel["y"].to_numpy(dtype=np.float64)
            vv = sub_vel["rapidez"].to_numpy(dtype=np.float64)
            conteo_vel, _, _ = np.histogram2d(xv, yv, bins=[bordes_x, bordes_y])
            suma_vel, _, _ = np.histogram2d(xv, yv, bins=[bordes_x, bordes_y], weights=vv)
            mapa_vel = np.where(
                conteo_vel > 0,
                suma_vel / np.where(conteo_vel > 0, conteo_vel, 1.0),
                np.nan,
            )
        else:
            conteo_vel = np.zeros_like(ocupacion)
            mapa_vel = np.full_like(ocupacion, np.nan)

        experimento.mapa_ocupacion = ocupacion
        experimento.mapa_densidad_media = densidad_celda
        experimento.bordes_x_mapa = bordes_x
        experimento.bordes_y_mapa = bordes_y
        experimento.metadatos["mapa_velocidad_media"] = mapa_vel

        # Correlación espacial entre densidad local de celda y velocidad media de celda
        celdas_representativas = (conteo_vel >= 10) & np.isfinite(mapa_vel)
        corr_espacial = 0.0
        if int(np.sum(celdas_representativas)) >= 5:
            d_vec = densidad_celda[celdas_representativas]
            v_vec = mapa_vel[celdas_representativas]
            if np.std(d_vec) > 0 and np.std(v_vec) > 0:
                corr_espacial = float(np.corrcoef(d_vec, v_vec)[0, 1])

        idx_max = np.unravel_index(int(np.argmax(densidad_celda)), densidad_celda.shape)
        x_pico = float(0.5 * (bordes_x[idx_max[0]] + bordes_x[idx_max[0] + 1]))
        y_pico = float(0.5 * (bordes_y[idx_max[1]] + bordes_y[idx_max[1] + 1]))

        return {
            "area_celda_m2": area_celda,
            "ocupacion_max_celda_obs": float(np.max(ocupacion)),
            "densidad_max_celda_pm2": float(np.max(densidad_celda)),
            "celda_pico_x_m": x_pico,
            "celda_pico_y_m": y_pico,
            "correlacion_espacial_ocupacion_velocidad": corr_espacial,
        }

    def _calcular_densidad_y_relacion_fundamental(
        self,
        experimento: Experimento,
        contexto: ContextoPipeline,
    ) -> dict[str, float]:
        """
        Calcula la evolución temporal de densidad \rho(t), velocidad media v(t) y flujo
        específico fundamental q(t) = \rho(t) * v(t) dentro del área central de medición.
        """
        area_region = (contexto.x_max_area - contexto.x_min_area) * contexto.ancho_corredor
        df = experimento.df_observaciones
        # Filtrar observaciones dentro del área longitudinal [-4, 4] (consistente con Lab 1)
        # y dentro del ancho físico del corredor [0, 5]
        sub_area = df.loc[df["en_corredor_central"]]

        if sub_area.empty:
            experimento.df_serie_temporal = pd.DataFrame()
            return {
                "area_referencia_m2": area_region,
                "densidad_media": 0.0,
                "densidad_maxima": 0.0,
                "densidad_std": 0.0,
                "velocidad_media_area": 0.0,
                "flujo_especifico_q_medio": 0.0,
                "correlacion_densidad_velocidad": 0.0,
            }

        agrupado = (
            sub_area.groupby("frame", sort=True)
            .agg(
                tiempo_s=("tiempo_s", "first"),
                n_peatones_area=("id_peaton", "count"),
                velocidad_media_area=("rapidez", "mean"),
                velocidad_mediana_area=("rapidez", "median"),
            )
            .reset_index()
        )
        agrupado["densidad_rho"] = agrupado["n_peatones_area"].to_numpy(dtype=np.float64) / area_region
        agrupado["flujo_especifico_q"] = (
            agrupado["densidad_rho"] * agrupado["velocidad_media_area"]
        )
        agrupado["experimento"] = experimento.nombre

        experimento.df_serie_temporal = agrupado

        densidad_media = float(agrupado["densidad_rho"].mean())
        densidad_maxima = float(agrupado["densidad_rho"].max())
        densidad_std = float(agrupado["densidad_rho"].std()) if len(agrupado) > 1 else 0.0

        validos_qv = agrupado.dropna(subset=["velocidad_media_area", "flujo_especifico_q"])
        vel_media_area = float(validos_qv["velocidad_media_area"].mean()) if not validos_qv.empty else 0.0
        q_medio = float(validos_qv["flujo_especifico_q"].mean()) if not validos_qv.empty else 0.0

        correlacion = 0.0
        if len(validos_qv) >= 3:
            r_arr = validos_qv["densidad_rho"].to_numpy(dtype=np.float64)
            v_arr = validos_qv["velocidad_media_area"].to_numpy(dtype=np.float64)
            if np.std(r_arr) > 0 and np.std(v_arr) > 0:
                correlacion = float(np.corrcoef(r_arr, v_arr)[0, 1])

        return {
            "area_referencia_m2": area_region,
            "densidad_media": densidad_media,
            "densidad_maxima": densidad_maxima,
            "densidad_std": densidad_std,
            "velocidad_media_area": vel_media_area,
            "flujo_especifico_q_medio": q_medio,
            "correlacion_densidad_velocidad": correlacion,
        }

    def _calcular_flujo_cruce(
        self,
        experimento: Experimento,
        fps: float,
        contexto: ContextoPipeline,
    ) -> dict[str, float]:
        """
        Calcula el flujo de cruce J = N / delta_t sobre la línea x = x_linea_flujo y
        su evolución temporal por ventanas compatibles con densidad y velocidad.
        """
        df = experimento.df_observaciones
        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        frames = df["frame"].to_numpy(dtype=np.int64)
        xs = df["x"].to_numpy(dtype=np.float64)
        x_linea = contexto.x_linea_flujo

        mismo_peaton = ids[1:] == ids[:-1]
        x1, x2 = xs[:-1], xs[1:]
        cruza = mismo_peaton & (
            ((x1 >= x_linea) & (x2 < x_linea)) | ((x1 <= x_linea) & (x2 > x_linea))
        )

        idx_cruces = np.flatnonzero(cruza)
        if idx_cruces.size == 0:
            experimento.df_flujo_temporal = pd.DataFrame()
            return {
                "peatones_cruzan_linea": 0.0,
                "intervalo_flujo_s": 0.0,
                "flujo_peatonal": 0.0,
                "flujo_especifico": 0.0,
            }

        # Tomar el primer cruce por peatón (consistente con el break por trayectoria en Lab 1)
        df_cruces = pd.DataFrame(
            {
                "id_peaton": ids[idx_cruces + 1],
                "frame_cruce": frames[idx_cruces + 1],
            }
        ).drop_duplicates(subset=["id_peaton"], keep="first")

        frames_cruce = df_cruces["frame_cruce"].to_numpy(dtype=np.int64)
        tiempos_cruce = frames_cruce.astype(np.float64) / fps

        frame_min = int(np.min(frames_cruce))
        frame_max = int(np.max(frames_cruce))
        delta_t = (frame_max - frame_min) / fps
        if delta_t <= 0.0 and len(frames) >= 2:
            delta_t = (int(np.max(frames)) - int(np.min(frames))) / fps

        n_cruces = float(len(frames_cruce))
        flujo = (n_cruces / delta_t) if delta_t > 0.0 else 0.0
        flujo_especifico_cruce = flujo / contexto.ancho_corredor

        # Evolución temporal del flujo J(t) en ventanas de ancho ventana_flujo_s
        t_min = float(np.min(tiempos_cruce))
        t_max = float(np.max(tiempos_cruce))
        dt_w = contexto.ventana_flujo_s
        if t_max > t_min and dt_w > 0:
            n_bins = max(1, int(np.ceil((t_max - t_min) / dt_w)))
            bordes_t = t_min + np.arange(n_bins + 1, dtype=np.float64) * dt_w
            conteos_w, _ = np.histogram(tiempos_cruce, bins=bordes_t)
            anchos_w = np.maximum(np.minimum(bordes_t[1:], t_max) - bordes_t[:-1], 1.0 / fps)
            # Para ventanas interiores usar dt_w exacto; ajustar última ventana si es parcial
            anchos_efectivos = np.where(bordes_t[1:] <= t_max + 1e-9, dt_w, anchos_w)
            flujo_w = conteos_w / anchos_efectivos

            # Emparejar cada ventana temporal con densidad y velocidad simultáneas en el ROI
            df_st = experimento.df_serie_temporal
            rho_w = np.full(n_bins, np.nan, dtype=np.float64)
            vel_w = np.full(n_bins, np.nan, dtype=np.float64)
            q_w = np.full(n_bins, np.nan, dtype=np.float64)
            if not df_st.empty:
                t_st = df_st["tiempo_s"].to_numpy(dtype=np.float64)
                r_st = df_st["densidad_rho"].to_numpy(dtype=np.float64)
                v_st = df_st["velocidad_media_area"].to_numpy(dtype=np.float64)
                q_st = df_st["flujo_especifico_q"].to_numpy(dtype=np.float64)
                idx_bin_st = np.digitize(t_st, bordes_t) - 1
                for b in range(n_bins):
                    m_b = idx_bin_st == b
                    if np.any(m_b):
                        rho_w[b] = float(np.nanmean(r_st[m_b]))
                        vel_w[b] = float(np.nanmean(v_st[m_b]))
                        q_w[b] = float(np.nanmean(q_st[m_b]))

            experimento.df_flujo_temporal = pd.DataFrame(
                {
                    "experimento": experimento.nombre,
                    "ventana_idx": np.arange(n_bins, dtype=np.int64),
                    "t_inicio_s": bordes_t[:-1],
                    "t_fin_s": bordes_t[1:],
                    "t_centro_s": 0.5 * (bordes_t[:-1] + bordes_t[1:]),
                    "t_relativo_s": 0.5 * (bordes_t[:-1] + bordes_t[1:]) - t_min,
                    "duracion_ventana_s": anchos_efectivos,
                    "n_cruces": conteos_w,
                    "flujo_J_ps": flujo_w,
                    "flujo_especifico_cruce_pms": flujo_w / contexto.ancho_corredor,
                    "densidad_media_ventana_pm2": rho_w,
                    "velocidad_media_ventana_ms": vel_w,
                    "flujo_especifico_q_ventana_pms": q_w,
                }
            )
        else:
            experimento.df_flujo_temporal = pd.DataFrame()

        flujo_max_ventana = (
            float(experimento.df_flujo_temporal["flujo_J_ps"].max())
            if not experimento.df_flujo_temporal.empty
            else flujo
        )

        return {
            "peatones_cruzan_linea": n_cruces,
            "intervalo_flujo_s": delta_t,
            "flujo_peatonal": flujo,
            "flujo_max_ventana_ps": flujo_max_ventana,
            "flujo_especifico": flujo_especifico_cruce,
        }
