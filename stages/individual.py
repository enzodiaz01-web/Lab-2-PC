"""Etapa de cálculos cinemáticos vectorizados con NumPy y benchmark frente a Lab 1."""

import math
import statistics
import time
from typing import Any

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisIndividual(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula trayectorias, rapidez, variación de rapidez e indicadores por peatón con NumPy."""

    def __init__(self) -> None:
        self.registros_benchmark: list[dict[str, Any]] = []

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Ejecuta los cálculos vectorizados por experimento y registra el benchmark comparativo."""
        self.registros_benchmark = []

        for experimento in experimentos:
            fps = float(
                contexto.fps
                if (contexto.fps is not None and contexto.fps > 0)
                else experimento.resultados_colectivos.get("fps_usado", contexto.fps_por_defecto)
            )
            experimento.resultados_colectivos["fps_usado"] = fps

            if experimento.df_observaciones.empty:
                continue

            # 1. Cálculos paso a paso 100% vectorizados sobre arreglos NumPy
            self._calcular_cinematica_vectorizada(experimento, fps)

            # 2. Agregación vectorizada de indicadores individuales por peatón
            self._agregar_indicadores_por_peaton(
                experimento,
                fps=fps,
                umbral_detencion=contexto.umbral_detencion_ms,
                x_linea=contexto.x_linea_flujo,
            )

            # 3. Comparación de rendimiento y consistencia numérica (Lab 1 iterativo vs Lab 2 NumPy)
            if contexto.repeticiones_benchmark > 0:
                fila_bench = self._ejecutar_benchmark_experimento(
                    experimento,
                    fps=fps,
                    repeticiones=contexto.repeticiones_benchmark,
                )
                self.registros_benchmark.append(fila_bench)

        # Benchmark consolidado sobre la totalidad de los experimentos cargados
        if contexto.repeticiones_benchmark > 0 and len(experimentos) > 1:
            fila_global = self._ejecutar_benchmark_global(
                experimentos,
                repeticiones=max(3, contexto.repeticiones_benchmark // 2),
            )
            self.registros_benchmark.append(fila_global)

        df_bench = pd.DataFrame(self.registros_benchmark)
        for exp in experimentos:
            exp.metadatos["df_benchmark_global"] = df_bench

        return experimentos

    def _calcular_cinematica_vectorizada(
        self,
        experimento: Experimento,
        fps: float,
    ) -> None:
        """Calcula d_i, delta_t_i, v_i y a_i^(t) mediante operaciones vectorizadas de NumPy."""
        df = experimento.df_observaciones
        n = len(df)

        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        frames = df["frame"].to_numpy(dtype=np.int64)
        xs = df["x"].to_numpy(dtype=np.float64)
        ys = df["y"].to_numpy(dtype=np.float64)
        tiempos = df["tiempo_s"].to_numpy(dtype=np.float64)

        dx_arr = np.full(n, np.nan, dtype=np.float64)
        dy_arr = np.full(n, np.nan, dtype=np.float64)
        dist_arr = np.full(n, np.nan, dtype=np.float64)
        dt_arr = np.full(n, np.nan, dtype=np.float64)
        t_vel_arr = np.full(n, np.nan, dtype=np.float64)
        rapidez_arr = np.full(n, np.nan, dtype=np.float64)
        acel_tang_arr = np.full(n, np.nan, dtype=np.float64)

        if n >= 2:
            mismo_peaton = ids[1:] == ids[:-1]
            diff_x = xs[1:] - xs[:-1]
            diff_y = ys[1:] - ys[:-1]
            diff_d = np.hypot(diff_x, diff_y)
            diff_dt = (frames[1:] - frames[:-1]).astype(np.float64) / fps
            t_medio_vel = 0.5 * (tiempos[:-1] + tiempos[1:])

            paso_valido = mismo_peaton & (diff_dt > 0.0)
            dt_seguro = np.where(paso_valido, diff_dt, 1.0)

            dx_arr[:-1] = np.where(paso_valido, diff_x, np.nan)
            dy_arr[:-1] = np.where(paso_valido, diff_y, np.nan)
            dist_arr[:-1] = np.where(paso_valido, diff_d, np.nan)
            dt_arr[:-1] = np.where(paso_valido, diff_dt, np.nan)
            t_vel_arr[:-1] = np.where(paso_valido, t_medio_vel, np.nan)
            rapidez_arr[:-1] = np.where(paso_valido, diff_d / dt_seguro, np.nan)

        # Variación temporal de la rapidez (aceleración tangencial aproximada):
        # a_i^(t) = (v_{i+1} - v_i) / (t^{(v)}_{i+1} - t^{(v)}_i)
        if n >= 3:
            v_curr = rapidez_arr[:-2]
            v_next = rapidez_arr[1:-1]
            tv_curr = t_vel_arr[:-2]
            tv_next = t_vel_arr[1:-1]
            mismo_peaton_acel = (ids[2:] == ids[:-2]) & np.isfinite(v_curr) & np.isfinite(v_next)
            dt_vel = tv_next - tv_curr
            acel_valida = mismo_peaton_acel & (dt_vel > 0.0)
            dt_vel_seguro = np.where(acel_valida, dt_vel, 1.0)
            acel_tang_arr[:-2] = np.where(acel_valida, (v_next - v_curr) / dt_vel_seguro, np.nan)

        df["dx"] = dx_arr
        df["dy"] = dy_arr
        df["distancia_paso"] = dist_arr
        df["dt"] = dt_arr
        df["tiempo_velocidad_s"] = t_vel_arr
        df["rapidez"] = rapidez_arr
        df["aceleracion_tangencial"] = acel_tang_arr

    def _agregar_indicadores_por_peaton(
        self,
        experimento: Experimento,
        fps: float,
        umbral_detencion: float,
        x_linea: float,
    ) -> None:
        """Agrega indicadores individuales por peatón con operaciones vectorizadas y Pandas."""
        df = experimento.df_observaciones
        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        frames = df["frame"].to_numpy(dtype=np.int64)
        xs = df["x"].to_numpy(dtype=np.float64)
        ys = df["y"].to_numpy(dtype=np.float64)
        dists = df["distancia_paso"].to_numpy(dtype=np.float64)
        rapidez = df["rapidez"].to_numpy(dtype=np.float64)
        acel = df["aceleracion_tangencial"].to_numpy(dtype=np.float64)

        cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [len(ids)]))
        ultimos = fines - 1

        id_unicos = ids[inicios]
        n_obs = fines - inicios
        x_ini, y_ini = xs[inicios], ys[inicios]
        x_fin, y_fin = xs[ultimos], ys[ultimos]
        frame_ini, frame_fin = frames[inicios], frames[ultimos]

        tiempo_total = (frame_fin - frame_ini).astype(np.float64) / fps
        dists_cero = np.where(np.isfinite(dists), dists, 0.0)
        distancia_total = np.add.reduceat(dists_cero, inicios)
        desplazamiento = np.hypot(x_fin - x_ini, y_fin - y_ini)

        velocidad_media = np.where(
            tiempo_total > 0.0,
            distancia_total / np.where(tiempo_total > 0.0, tiempo_total, 1.0),
            0.0,
        )
        eficiencia = np.where(
            distancia_total > 0.0,
            desplazamiento / np.where(distancia_total > 0.0, distancia_total, 1.0),
            0.0,
        )

        rapidez_cero = np.where(np.isfinite(rapidez), rapidez, 0.0)
        velocidad_maxima = np.maximum.reduceat(rapidez_cero, inicios)
        n_pasos = np.maximum(n_obs - 1, 1)
        rapidez_media_pasos = np.add.reduceat(rapidez_cero, inicios) / n_pasos

        acel_abs_cero = np.where(np.isfinite(acel), np.abs(acel), 0.0)
        conteo_acel = np.add.reduceat(np.isfinite(acel).astype(np.int64), inicios)
        acel_media_abs = np.where(
            conteo_acel > 0,
            np.add.reduceat(acel_abs_cero, inicios) / np.where(conteo_acel > 0, conteo_acel, 1),
            0.0,
        )

        # Detección de intervalos de detención consistente con el criterio de Lab 1 (v_i < umbral)
        dt_base = 1.0 / fps
        cant_detenciones = np.zeros(len(id_unicos), dtype=np.float64)
        tiempo_detenido_s = np.zeros(len(id_unicos), dtype=np.float64)
        cruza_linea = np.zeros(len(id_unicos), dtype=bool)

        for idx_p, (ini, fin) in enumerate(zip(inicios, fines)):
            if fin - ini < 2:
                continue
            v_seg = rapidez[ini : fin - 1]
            fr_seg = frames[ini:fin]
            x_seg = xs[ini:fin]

            # Cruce de línea transversal x = x_linea
            cruce_mask = ((x_seg[:-1] >= x_linea) & (x_seg[1:] < x_linea)) | (
                (x_seg[:-1] <= x_linea) & (x_seg[1:] > x_linea)
            )
            cruza_linea[idx_p] = bool(np.any(cruce_mask))

            # Rachas contiguas donde v_i < umbral_detencion
            lento = np.isfinite(v_seg) & (v_seg < umbral_detencion)
            if np.any(lento):
                trans = np.diff(lento.astype(np.int8), prepend=0, append=0)
                r_ini = np.flatnonzero(trans == 1)
                r_fin = np.flatnonzero(trans == -1)
                cant_detenciones[idx_p] = float(len(r_ini))
                frames_ini_det = fr_seg[r_ini]
                # En Lab 1: si cierra antes del final usa obs[i-1].frame (fr_seg[r_fin]),
                # si sigue detenido hasta el final usa obs[-1].frame (fr_seg[r_fin])
                frames_fin_det = fr_seg[r_fin]
                tiempo_detenido_s[idx_p] = float(np.sum((frames_fin_det - frames_ini_det + 1) * dt_base))

        porcentaje_detenido = np.where(
            tiempo_total > 0.0,
            (tiempo_detenido_s / np.where(tiempo_total > 0.0, tiempo_total, 1.0)) * 100.0,
            0.0,
        )

        df_peatones = pd.DataFrame(
            {
                "experimento": experimento.nombre,
                "id_peaton": id_unicos,
                "n_observaciones": n_obs,
                "frame_inicio": frame_ini,
                "frame_fin": frame_fin,
                "x_inicial": x_ini,
                "y_inicial": y_ini,
                "x_final": x_fin,
                "y_final": y_fin,
                "tiempo_total": tiempo_total,
                "distancia_total": distancia_total,
                "desplazamiento": desplazamiento,
                "velocidad_media": velocidad_media,
                "rapidez_media_pasos": rapidez_media_pasos,
                "velocidad_maxima": velocidad_maxima,
                "aceleracion_media_abs": acel_media_abs,
                "eficiencia": eficiencia,
                "cant_detenciones": cant_detenciones,
                "tiempo_detenido_s": tiempo_detenido_s,
                "porcentaje_detenido": porcentaje_detenido,
                "cruza_linea_x0": cruza_linea,
            }
        )
        experimento.df_peatones = df_peatones

        # Sincronizar diccionario resultados_individuales (compatibilidad directa con Lab 1)
        columnas_compat = [
            "x_inicial",
            "y_inicial",
            "x_final",
            "y_final",
            "tiempo_total",
            "distancia_total",
            "desplazamiento",
            "velocidad_media",
            "eficiencia",
            "velocidad_maxima",
            "cant_detenciones",
            "tiempo_detenido_s",
            "porcentaje_detenido",
        ]
        registros = df_peatones[["id_peaton", *columnas_compat]].to_dict(orient="records")
        experimento.resultados_individuales = {
            int(r["id_peaton"]): {k: float(r[k]) for k in columnas_compat}
            for r in registros
        }

    # --- Sección 5.3: Comparación cuantitativa de implementaciones (Lab 1 vs NumPy) ---

    @staticmethod
    def _kernel_iterativo_lab1(
        trayectorias: list[Trayectoria],
        fps: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ejecuta el cálculo iterativo clásico del Laboratorio 1 (bucles Python + math.sqrt)."""
        n_t = len(trayectorias)
        distancias = np.empty(n_t, dtype=np.float64)
        vel_medias = np.empty(n_t, dtype=np.float64)
        vel_maximas = np.empty(n_t, dtype=np.float64)

        for idx, tray in enumerate(trayectorias):
            obs = tray.observaciones
            d_total = 0.0
            v_max = 0.0
            for i in range(1, len(obs)):
                dx = obs[i].x - obs[i - 1].x
                dy = obs[i].y - obs[i - 1].y
                d_i = math.sqrt(dx * dx + dy * dy)
                d_total += d_i
                dt_i = (obs[i].frame - obs[i - 1].frame) / fps
                if dt_i > 0.0:
                    v_i = d_i / dt_i
                    if v_i > v_max:
                        v_max = v_i
            dt_total = (obs[-1].frame - obs[0].frame) / fps if len(obs) >= 2 else 0.0
            distancias[idx] = d_total
            vel_medias[idx] = (d_total / dt_total) if dt_total > 0.0 else 0.0
            vel_maximas[idx] = v_max

        return distancias, vel_medias, vel_maximas

    @staticmethod
    def _kernel_vectorizado_numpy(
        ids: np.ndarray,
        frames: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        inicios: np.ndarray,
        ultimos: np.ndarray,
        fps: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ejecuta exactamente las mismas operaciones mediante arreglos vectorizados de NumPy."""
        mismo = ids[1:] == ids[:-1]
        d_paso = np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1])
        dt_paso = (frames[1:] - frames[:-1]).astype(np.float64) / fps
        valido = mismo & (dt_paso > 0.0)

        d_full = np.zeros(len(ids), dtype=np.float64)
        v_full = np.zeros(len(ids), dtype=np.float64)
        d_full[:-1] = np.where(valido, d_paso, 0.0)
        v_full[:-1] = np.where(valido, d_paso / np.where(valido, dt_paso, 1.0), 0.0)

        distancias = np.add.reduceat(d_full, inicios)
        dt_total = (frames[ultimos] - frames[inicios]).astype(np.float64) / fps
        vel_medias = np.where(
            dt_total > 0.0,
            distancias / np.where(dt_total > 0.0, dt_total, 1.0),
            0.0,
        )
        vel_maximas = np.maximum.reduceat(v_full, inicios)
        return distancias, vel_medias, vel_maximas

    def _ejecutar_benchmark_experimento(
        self,
        experimento: Experimento,
        fps: float,
        repeticiones: int,
    ) -> dict[str, Any]:
        df = experimento.df_observaciones
        ids = df["id_peaton"].to_numpy(dtype=np.int64)
        frames = df["frame"].to_numpy(dtype=np.int64)
        xs = df["x"].to_numpy(dtype=np.float64)
        ys = df["y"].to_numpy(dtype=np.float64)
        cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [len(ids)]))
        ultimos = fines - 1

        # Calentamiento previo
        d_py, vm_py, vmax_py = self._kernel_iterativo_lab1(experimento.trayectorias, fps)
        d_np, vm_np, vmax_np = self._kernel_vectorizado_numpy(
            ids, frames, xs, ys, inicios, ultimos, fps
        )

        tiempos_py: list[float] = []
        tiempos_np: list[float] = []
        for _ in range(repeticiones):
            t0 = time.perf_counter()
            self._kernel_iterativo_lab1(experimento.trayectorias, fps)
            tiempos_py.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            self._kernel_vectorizado_numpy(ids, frames, xs, ys, inicios, ultimos, fps)
            tiempos_np.append((time.perf_counter() - t0) * 1000.0)

        mediana_py = statistics.median(tiempos_py)
        mediana_np = statistics.median(tiempos_np)
        media_py = statistics.mean(tiempos_py)
        media_np = statistics.mean(tiempos_np)
        std_py = statistics.stdev(tiempos_py) if repeticiones > 1 else 0.0
        std_np = statistics.stdev(tiempos_np) if repeticiones > 1 else 0.0

        max_diff_dist = float(np.max(np.abs(d_py - d_np))) if len(d_py) else 0.0
        max_diff_vmed = float(np.max(np.abs(vm_py - vm_np))) if len(vm_py) else 0.0
        max_diff_vmax = float(np.max(np.abs(vmax_py - vmax_np))) if len(vmax_py) else 0.0

        return {
            "experimento": experimento.nombre,
            "n_observaciones": int(len(ids)),
            "n_peatones": int(len(experimento.trayectorias)),
            "repeticiones": repeticiones,
            "tiempo_lab1_mediana_ms": round(mediana_py, 4),
            "tiempo_lab1_media_ms": round(media_py, 4),
            "tiempo_lab1_std_ms": round(std_py, 4),
            "tiempo_numpy_mediana_ms": round(mediana_np, 4),
            "tiempo_numpy_media_ms": round(media_np, 4),
            "tiempo_numpy_std_ms": round(std_np, 4),
            "speedup_mediana_x": round(mediana_py / mediana_np, 2) if mediana_np > 0 else 0.0,
            "max_diff_distancia_m": max_diff_dist,
            "max_diff_vel_media_ms": max_diff_vmed,
            "max_diff_vel_max_ms": max_diff_vmax,
            "consistente_tol_1e9": bool(
                max(max_diff_dist, max_diff_vmed, max_diff_vmax) < 1e-9
            ),
        }

    def _ejecutar_benchmark_global(
        self,
        experimentos: list[Experimento],
        repeticiones: int,
    ) -> dict[str, Any]:
        """Evalúa el rendimiento acumulado procesando los 9 experimentos completos."""
        datos_prep = []
        total_obs = 0
        total_peatones = 0
        for exp in experimentos:
            if exp.df_observaciones.empty:
                continue
            fps = float(exp.resultados_colectivos.get("fps_usado", 16.0))
            df = exp.df_observaciones
            ids = df["id_peaton"].to_numpy(dtype=np.int64)
            frames = df["frame"].to_numpy(dtype=np.int64)
            xs = df["x"].to_numpy(dtype=np.float64)
            ys = df["y"].to_numpy(dtype=np.float64)
            cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
            inicios = np.concatenate(([0], cortes))
            fines = np.concatenate((cortes, [len(ids)]))
            datos_prep.append((exp.trayectorias, ids, frames, xs, ys, inicios, fines - 1, fps))
            total_obs += len(ids)
            total_peatones += len(exp.trayectorias)

        tiempos_py: list[float] = []
        tiempos_np: list[float] = []
        max_err = 0.0

        for r in range(repeticiones):
            t0 = time.perf_counter()
            salidas_py = [self._kernel_iterativo_lab1(tr, fps) for tr, *_, fps in datos_prep]
            tiempos_py.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            salidas_np = [
                self._kernel_vectorizado_numpy(ids, fr, xs, ys, ini, ult, fps)
                for _, ids, fr, xs, ys, ini, ult, fps in datos_prep
            ]
            tiempos_np.append((time.perf_counter() - t0) * 1000.0)

            if r == 0:
                for (dp, vmp, vxp), (dn, vmn, vxn) in zip(salidas_py, salidas_np):
                    if len(dp):
                        err_local = max(
                            float(np.max(np.abs(dp - dn))),
                            float(np.max(np.abs(vmp - vmn))),
                            float(np.max(np.abs(vxp - vxn))),
                        )
                        max_err = max(max_err, err_local)

        mediana_py = statistics.median(tiempos_py)
        mediana_np = statistics.median(tiempos_np)
        return {
            "experimento": "TOTAL_GLOBAL",
            "n_observaciones": total_obs,
            "n_peatones": total_peatones,
            "repeticiones": repeticiones,
            "tiempo_lab1_mediana_ms": round(mediana_py, 4),
            "tiempo_lab1_media_ms": round(statistics.mean(tiempos_py), 4),
            "tiempo_lab1_std_ms": round(statistics.stdev(tiempos_py), 4) if repeticiones > 1 else 0.0,
            "tiempo_numpy_mediana_ms": round(mediana_np, 4),
            "tiempo_numpy_media_ms": round(statistics.mean(tiempos_np), 4),
            "tiempo_numpy_std_ms": round(statistics.stdev(tiempos_np), 4) if repeticiones > 1 else 0.0,
            "speedup_mediana_x": round(mediana_py / mediana_np, 2) if mediana_np > 0 else 0.0,
            "max_diff_distancia_m": max_err,
            "max_diff_vel_media_ms": max_err,
            "max_diff_vel_max_ms": max_err,
            "consistente_tol_1e9": bool(max_err < 1e-9),
        }
