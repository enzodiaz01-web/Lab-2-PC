"""Etapa de validación, limpieza y organización de datos mediante Pandas."""

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.observacion import Observacion
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class PreparacionTrayectorias(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Valida las observaciones experimentales en DataFrames y reconstruye trayectorias."""

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Aplica reglas de validación documentadas sobre cada experimento."""
        for experimento in experimentos:
            self._validar_y_preparar_experimento(experimento, contexto)
        return experimentos

    def _validar_y_preparar_experimento(
        self,
        experimento: Experimento,
        contexto: ContextoPipeline,
    ) -> None:
        df_raw = experimento.df_crudo
        n_inicial = len(df_raw)
        filas_malformadas = int(experimento.metadatos.get("filas_malformadas_omitidas", 0))

        if n_inicial == 0:
            experimento.df_observaciones = pd.DataFrame()
            experimento.reporte_validacion = {
                "experimento": experimento.nombre,
                "registros_crudos": 0,
                "registros_validos": 0,
            }
            return

        # 1. Validar ausencia de NaN o Inf en cualquiera de las columnas
        arr_num = df_raw[["id_peaton", "frame", "x", "y", "z"]].to_numpy(dtype=np.float64)
        mask_finito = np.isfinite(arr_num).all(axis=1)
        n_nan_inf = int((~mask_finito).sum())
        df = df_raw.loc[mask_finito].copy()

        # 2. Validar identificadores positivos, frames no negativos y valores enteros exactos
        es_id_entero = (df["id_peaton"] % 1 == 0) & (df["id_peaton"] > 0)
        es_frame_entero = (df["frame"] % 1 == 0) & (df["frame"] >= 0)
        mask_id_frame = es_id_entero & es_frame_entero
        n_id_frame_invalido = int((~mask_id_frame).sum())
        df = df.loc[mask_id_frame].copy()

        df["id_peaton"] = df["id_peaton"].astype(np.int64)
        df["frame"] = df["frame"].astype(np.int64)

        # 3. Validar coordenada vertical física (z > 0 descarta marcadores de calibración en piso z=0)
        mask_z_valido = df["z"] > 0.0
        n_calibracion_z = int((~mask_z_valido).sum())
        df = df.loc[mask_z_valido].copy()

        # 4. Verificar orden temporal original antes de ordenar
        diffs_crudos = df.groupby("id_peaton", sort=False)["frame"].diff()
        n_desordenados = int((diffs_crudos < 0).sum())

        # Ordenar de forma determinista por peatón y frame
        df = df.sort_values(["id_peaton", "frame"], kind="mergesort")

        # 5. Detectar y eliminar frames duplicados por peatón (evita delta_t = 0 y división por cero)
        mask_duplicados = df.duplicated(subset=["id_peaton", "frame"], keep="first")
        n_duplicados = int(mask_duplicados.sum())
        if n_duplicados > 0:
            df = df.loc[~mask_duplicados].copy()

        # 6. Disponibilidad de observaciones suficientes por peatón (mínimo 2 observaciones)
        conteo_por_peaton = df.groupby("id_peaton")["frame"].transform("size")
        mask_suficientes = conteo_por_peaton >= 2
        n_registros_cortos = int((~mask_suficientes).sum())
        n_peatones_cortos = int(df.loc[~mask_suficientes, "id_peaton"].nunique())
        df = df.loc[mask_suficientes].reset_index(drop=True)

        # 7. Verificación de intervalos temporales e identificación de frames faltantes (gaps)
        fps = float(experimento.resultados_colectivos.get("fps_usado", contexto.fps_por_defecto))
        if fps <= 0:
            raise ValueError(f"FPS inválido ({fps}) para el experimento {experimento.nombre}")

        saltos_frame = df.groupby("id_peaton")["frame"].diff()
        n_intervalos_no_positivos = int((saltos_frame <= 0).sum())
        if n_intervalos_no_positivos > 0:
            raise RuntimeError(
                f"Se detectaron {n_intervalos_no_positivos} intervalos temporales <= 0 tras limpieza."
            )

        mask_gaps = saltos_frame > 1
        n_saltos_faltantes = int(mask_gaps.sum())
        frames_faltantes_totales = int((saltos_frame.loc[mask_gaps] - 1).sum()) if n_saltos_faltantes > 0 else 0
        max_salto_frame = int(saltos_frame.max()) if not saltos_frame.dropna().empty else 1

        # 8. Consistencia geométrica y columnas derivadas espaciales/temporales
        df.insert(0, "experimento", experimento.nombre)
        df["tiempo_s"] = df["frame"].to_numpy(dtype=np.float64) / fps
        df["en_ancho_corredor"] = (df["y"] >= contexto.y_min_area) & (df["y"] <= contexto.y_max_area)
        df["en_largo_area"] = (df["x"] >= contexto.x_min_area) & (df["x"] <= contexto.x_max_area)
        df["en_corredor_central"] = df["en_ancho_corredor"] & df["en_largo_area"]

        # Detectar sentido predominante de marcha del experimento
        dx_peaton = df.groupby("id_peaton")["x"].last() - df.groupby("id_peaton")["x"].first()
        mediana_dx = float(dx_peaton.median()) if not dx_peaton.empty else 0.0
        sentido_marcha = (
            "izquierda_a_derecha" if mediana_dx >= 0 else "derecha_a_izquierda"
        )
        experimento.metadatos["sentido_marcha"] = sentido_marcha

        n_fuera_y = int((~df["en_ancho_corredor"]).sum())
        n_en_roi = int(df["en_corredor_central"].sum())

        experimento.df_observaciones = df
        # Liberar DataFrame crudo para optimizar uso de memoria en datasets masivos
        experimento.df_crudo = pd.DataFrame()

        # Reconstruir entidades OOP Trayectoria/Observacion para compatibilidad con Lab 1 y Benchmark
        experimento.observaciones, experimento.trayectorias = self._construir_entidades_oop(df)

        experimento.reporte_validacion = {
            "experimento": experimento.nombre,
            "fps_archivo": float(experimento.metadatos.get("fps_archivo", fps)),
            "fps_usado": fps,
            "unidad_espacial": str(experimento.metadatos.get("unidad_normalizada", "m")),
            "sentido_marcha": sentido_marcha,
            "b1_m": experimento.metadatos.get("b1_m"),
            "b2_m": experimento.metadatos.get("b2_m"),
            "registros_crudos": n_inicial + filas_malformadas,
            "filas_malformadas_omitidas": filas_malformadas,
            "registros_nan_o_inf": n_nan_inf,
            "registros_id_o_frame_invalido": n_id_frame_invalido,
            "registros_calibracion_z_invalido": n_calibracion_z,
            "transiciones_desordenadas_corregidas": n_desordenados,
            "frames_duplicados_eliminados": n_duplicados,
            "peatones_obs_insuficientes": n_peatones_cortos,
            "registros_trayectorias_cortas": n_registros_cortos,
            "saltos_frames_faltantes": n_saltos_faltantes,
            "frames_faltantes_totales": frames_faltantes_totales,
            "max_salto_frames": max_salto_frame,
            "intervalos_invalidos_post_limpieza": n_intervalos_no_positivos,
            "registros_validos": len(df),
            "peatones_validos": int(df["id_peaton"].nunique()),
            "registros_en_roi_central": n_en_roi,
            "registros_fuera_ancho_corredor": n_fuera_y,
            "x_min_m": round(float(df["x"].min()), 4) if len(df) else 0.0,
            "x_max_m": round(float(df["x"].max()), 4) if len(df) else 0.0,
            "y_min_m": round(float(df["y"].min()), 4) if len(df) else 0.0,
            "y_max_m": round(float(df["y"].max()), 4) if len(df) else 0.0,
            "z_min_m": round(float(df["z"].min()), 4) if len(df) else 0.0,
            "z_max_m": round(float(df["z"].max()), 4) if len(df) else 0.0,
        }

    def _construir_entidades_oop(
        self,
        df: pd.DataFrame,
    ) -> tuple[list[Observacion], list[Trayectoria]]:
        """Construye objetos Observacion y Trayectoria de forma eficiente desde arreglos validados."""
        if df.empty:
            return [], []

        ids = df["id_peaton"].to_numpy(dtype=int)
        frames = df["frame"].to_numpy(dtype=int)
        xs = df["x"].to_numpy(dtype=float)
        ys = df["y"].to_numpy(dtype=float)
        zs = df["z"].to_numpy(dtype=float)

        observaciones = [
            Observacion(id_p, fr, x, y, z)
            for id_p, fr, x, y, z in zip(ids, frames, xs, ys, zs)
        ]

        # Índices donde cambia el id_peaton (ya ordenado por id_peaton, frame)
        cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [len(ids)]))

        trayectorias = [
            Trayectoria(id_peaton=int(ids[ini]), observaciones=observaciones[ini:fin])
            for ini, fin in zip(inicios, fines)
        ]
        return observaciones, trayectorias
