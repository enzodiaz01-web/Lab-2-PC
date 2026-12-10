"""Etapa de generación automática de visualizaciones científicas con Matplotlib y Seaborn."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from stages.estadistica import AnalisisEstadistico


class GeneracionVisualizaciones(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):
    """Genera y almacena automáticamente las visualizaciones científicas requeridas."""

    DPI_EXPORTACION: int = 220
    MIN_PEATONES_SERIE_COLECTIVA: int = 5

    def ejecutar(
        self,
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
    ) -> ResultadoAnalisis:
        """Genera las visualizaciones 1, 2, 3, 4, 5 y 8 en el directorio de salida."""
        experimentos = [e for e in resultados.experimentos if not e.df_observaciones.empty]
        if not experimentos:
            return resultados

        plt.rcParams.update(
            {
                "font.size": 10,
                "axes.titlesize": 11,
                "axes.labelsize": 10,
                "legend.fontsize": 8.5,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "axes.grid": True,
                "grid.alpha": 0.28,
                "grid.linestyle": "--",
                "figure.facecolor": "white",
            }
        )

        carpeta_graficos = Path(contexto.ruta_salida) / "graficos"
        carpeta_graficos.mkdir(parents=True, exist_ok=True)
        ext = contexto.formato_graficos.lower().lstrip(".")

        generadores = [
            ("01_trayectorias_espaciales", self._vis_1_trayectorias_espaciales),
            ("02_histograma_velocidades", self._vis_2_histograma_velocidades),
            ("03_boxplot_velocidades_experimento", self._vis_3_boxplot_experimentos),
            ("04_serie_temporal_velocidad_suavizado", self._vis_4_serie_temporal_velocidad),
            ("05_mapa_calor_espacial", self._vis_5_mapas_calor),
            ("06_espaciamiento_vs_velocidad", self._vis_6_espaciamiento_vs_velocidad),
            ("07_grafico_residuos", self._vis_7_grafico_residuos),
            ("08_comparacion_flujo_densidad", self._vis_8_flujo_y_densidad),
        ]

        rutas: list[str] = []
        for nombre_base, funcion in generadores:
            ruta_archivo = carpeta_graficos / f"{nombre_base}.{ext}"
            funcion(experimentos, resultados, contexto, ruta_archivo)
            rutas.append(str(ruta_archivo))

        resultados.rutas_graficos.extend(rutas)
        return resultados

    @staticmethod
    def _seleccionar_representativos(
        experimentos: list[Experimento],
        cantidad: int = 4,
    ) -> list[Experimento]:
        """Selecciona experimentos espaciados por nivel de densidad (libre -> congestionado)."""
        if len(experimentos) <= cantidad:
            return list(experimentos)

        preferidos = ["uni_corr_500_01", "uni_corr_500_03", "uni_corr_500_05", "uni_corr_500_09"]
        mapa = {e.nombre: e for e in experimentos}
        if cantidad == 4 and all(p in mapa for p in preferidos):
            return [mapa[p] for p in preferidos]

        ordenados = sorted(
            experimentos,
            key=lambda e: float(e.resultados_colectivos.get("densidad_media", 0.0)),
        )
        indices = np.linspace(0, len(ordenados) - 1, cantidad, dtype=int)
        return [ordenados[i] for i in indices]

    @staticmethod
    def _etiqueta_corta(nombre: str) -> str:
        return nombre.replace("uni_corr_500_", "Exp ")

    # --- Visualización 1: Trayectorias espaciales ---

    def _vis_1_trayectorias_espaciales(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        n_paneles = len(seleccion)
        ncols = 2 if n_paneles > 1 else 1
        nrows = int(np.ceil(n_paneles / ncols))

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(13.5, 3.8 * nrows), squeeze=False, constrained_layout=True
        )
        norm = plt.Normalize(vmin=0.0, vmax=2.0)
        cmap = plt.get_cmap("viridis")
        lc_ref = None

        for idx, exp in enumerate(seleccion):
            ax = axes[idx // ncols][idx % ncols]
            df = exp.df_observaciones
            ids_unicos = df["id_peaton"].unique()
            n_muestra = min(50, len(ids_unicos))
            idx_muestra = np.linspace(0, len(ids_unicos) - 1, n_muestra, dtype=int)
            ids_sel = ids_unicos[idx_muestra]

            sub = df.loc[df["id_peaton"].isin(ids_sel)]
            segmentos = []
            velocidades_seg = []
            for _, g in sub.groupby("id_peaton", sort=False):
                pts = g[["x", "y"]].to_numpy(dtype=np.float64)
                vels = g["rapidez"].to_numpy(dtype=np.float64)[:-1]
                val = np.isfinite(vels)
                if len(pts) >= 2 and np.any(val):
                    segs_p = np.stack([pts[:-1], pts[1:]], axis=1)[val]
                    segmentos.append(segs_p)
                    velocidades_seg.append(vels[val])

            if segmentos:
                todos_seg = np.concatenate(segmentos, axis=0)
                todas_vel = np.concatenate(velocidades_seg, axis=0)
                lc = LineCollection(
                    todos_seg, cmap=cmap, norm=norm, linewidths=1.0, alpha=0.8
                )
                lc.set_array(todas_vel)
                ax.add_collection(lc)
                lc_ref = lc

            # Límites físicos del corredor y área central de medición
            ax.axhline(contexto.y_min_area, color="#222222", lw=1.4, label="Muros corredor (0 y 5 m)")
            ax.axhline(contexto.y_max_area, color="#222222", lw=1.4)
            ax.axvline(contexto.x_min_area, color="#666666", lw=1.0, ls="--", label="ROI central [-4, 4] m")
            ax.axvline(contexto.x_max_area, color="#666666", lw=1.0, ls="--")
            ax.axvline(contexto.x_linea_flujo, color="#d62728", lw=1.1, ls=":", label="Línea de cruce x = 0 m")

            rc = exp.resultados_colectivos
            sentido = exp.metadatos.get("sentido_marcha", "")
            flecha = "Sentido: Izq → Der" if sentido == "izquierda_a_derecha" else "Sentido: Der → Izq"
            ax.set_xlim(-8.5, 8.5)
            ax.set_ylim(-2.8 if exp.nombre.endswith("09") else -0.6, 5.5)
            ax.set_xlabel("Posición longitudinal x (m)")
            ax.set_ylabel("Posición transversal y (m)")
            ax.set_title(
                f"{self._etiqueta_corta(exp.nombre)} ({flecha}) | "
                f"ρ={rc.get('densidad_media', 0):.2f} p/m², "
                f"v={rc.get('velocidad_media', 0):.2f} m/s, "
                f"E={rc.get('eficiencia_media', 0):.2f}"
            )
            if idx == 0:
                ax.legend(loc="upper right", framealpha=0.9)

        for idx in range(n_paneles, nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        if lc_ref is not None:
            cbar = fig.colorbar(lc_ref, ax=axes, orientation="vertical", fraction=0.022, pad=0.02)
            cbar.set_label("Rapidez instantánea v (m/s)")

        fig.suptitle(
            "Visualización 1: Trayectorias espaciales muestreadas coloreadas por rapidez instantánea",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 2: Histograma de velocidades ---

    def _vis_2_histograma_velocidades(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
        bins = np.linspace(0.0, 2.5, 55)
        xs_kde = np.linspace(0.0, 2.5, 250)

        for exp, color in zip(seleccion, colores):
            v = exp.df_observaciones["rapidez"].dropna().to_numpy(dtype=np.float64)
            v_clip = v[(v >= 0.0) & (v <= 3.0)]
            if v_clip.size == 0:
                continue
            mediana = float(np.median(v))
            ax1.hist(
                v_clip,
                bins=bins,
                density=True,
                alpha=0.22,
                color=color,
                edgecolor=color,
                linewidth=0.7,
            )
            if v_clip.size >= 20 and np.std(v_clip) > 1e-4:
                muestra_kde = (
                    v_clip[np.linspace(0, len(v_clip) - 1, 8000, dtype=int)]
                    if len(v_clip) > 8000
                    else v_clip
                )
                kde = gaussian_kde(muestra_kde)
                ax1.plot(
                    xs_kde,
                    kde(xs_kde),
                    color=color,
                    lw=2.0,
                    label=f"{self._etiqueta_corta(exp.nombre)} (mediana={mediana:.2f} m/s)",
                )
            ax1.axvline(mediana, color=color, ls="--", lw=1.1, alpha=0.85)

        ax1.set_xlim(0.0, 2.5)
        ax1.set_xlabel("Rapidez instantánea v (m/s)")
        ax1.set_ylabel("Densidad de probabilidad")
        ax1.set_title("(A) Distribución de rapidez instantánea por régimen experimental")
        ax1.legend(loc="upper right")

        # Panel B: Comparación de unidad de análisis (instantánea vs media por peatón)
        extremos = [seleccion[0], seleccion[-1]] if len(seleccion) >= 2 else [seleccion[0]]
        col_ext = ["#1f77b4", "#d62728"]
        for exp, col in zip(extremos, col_ext):
            v_inst = exp.df_observaciones["rapidez"].dropna().to_numpy(dtype=np.float64)
            v_peat = exp.df_peatones["velocidad_media"].dropna().to_numpy(dtype=np.float64)
            etq = self._etiqueta_corta(exp.nombre)
            ax2.hist(
                v_inst[(v_inst >= 0) & (v_inst <= 2.5)],
                bins=40,
                density=True,
                histtype="step",
                lw=1.8,
                ls="-",
                color=col,
                label=f"{etq} — Instantánea (media={np.mean(v_inst):.2f} m/s)",
            )
            ax2.hist(
                v_peat[(v_peat >= 0) & (v_peat <= 2.5)],
                bins=25,
                density=True,
                alpha=0.28,
                color=col,
                label=f"{etq} — Por peatón (media={np.mean(v_peat):.2f} m/s)",
            )

        ax2.set_xlim(0.0, 2.5)
        ax2.set_xlabel("Velocidad / Rapidez (m/s)")
        ax2.set_ylabel("Densidad de probabilidad")
        ax2.set_title("(B) Efecto de la unidad de análisis: pasos instantáneos vs. peatones")
        ax2.legend(loc="upper right")

        fig.suptitle(
            "Visualización 2: Histogramas y densidades empíricas de velocidad peatonal",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 3: Diagrama de caja por experimento ---

    def _vis_3_boxplot_experimentos(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 8.2), sharex=True, constrained_layout=True)

        estadisticas_bxp = []
        datos_peatones = []
        etiquetas = []

        for exp in experimentos:
            etq = self._etiqueta_corta(exp.nombre)
            etiquetas.append(etq)
            st = exp.estadisticos_velocidad.get("instantanea", {})
            v = exp.df_observaciones["rapidez"].dropna().to_numpy(dtype=np.float64)

            q1, med, q3 = st.get("q1", 0.0), st.get("mediana", 0.0), st.get("q3", 0.0)
            lim_inf = st.get("limite_inferior_iqr", 0.0)
            lim_sup = st.get("limite_superior_iqr", 0.0)

            dentro = v[(v >= lim_inf) & (v <= lim_sup)]
            whislo = float(np.min(dentro)) if dentro.size else q1
            whishi = float(np.max(dentro)) if dentro.size else q3
            fliers = v[(v < lim_inf) | (v > lim_sup)]
            if fliers.size > 250:
                idx_f = np.linspace(0, fliers.size - 1, 250, dtype=int)
                fliers_plot = fliers[idx_f]
            else:
                fliers_plot = fliers

            estadisticas_bxp.append(
                {
                    "label": etq,
                    "med": med,
                    "q1": q1,
                    "q3": q3,
                    "whislo": whislo,
                    "whishi": whishi,
                    "mean": st.get("media", 0.0),
                    "fliers": fliers_plot,
                }
            )
            datos_peatones.append(
                exp.df_peatones["velocidad_media"].dropna().to_numpy(dtype=np.float64)
            )

        bxp1 = ax1.bxp(
            estadisticas_bxp,
            showmeans=True,
            showfliers=True,
            patch_artist=True,
            flierprops={"marker": "o", "markersize": 2.3, "alpha": 0.35, "markeredgecolor": "#d62728"},
            meanprops={"marker": "D", "markersize": 4.5, "markerfacecolor": "#ff7f0e", "markeredgecolor": "black"},
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        cmap = plt.get_cmap("Blues")
        for idx, patch in enumerate(bxp1["boxes"]):
            patch.set_facecolor(cmap(0.30 + 0.55 * idx / max(1, len(experimentos) - 1)))
            patch.set_alpha(0.85)

        for idx, exp in enumerate(experimentos, start=1):
            pct = exp.estadisticos_velocidad.get("instantanea", {}).get("pct_atipicos", 0.0)
            ax1.text(
                idx,
                2.82,
                f"{pct:.1f}% IQR",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#444444",
            )

        ax1.set_ylim(-0.05, 3.05)
        ax1.set_ylabel("Rapidez instantánea v (m/s)")
        ax1.set_title(
            "(A) Dispersión de rapidez instantánea por experimento (diamante = media, puntos rojos = atípicos IQR, % superior = tasa IQR)"
        )

        bp2 = ax2.boxplot(
            datos_peatones,
            tick_labels=etiquetas,
            showmeans=True,
            patch_artist=True,
            flierprops={"marker": "o", "markersize": 3.0, "alpha": 0.5, "markeredgecolor": "#9467bd"},
            meanprops={"marker": "D", "markersize": 4.5, "markerfacecolor": "#ff7f0e", "markeredgecolor": "black"},
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        cmap2 = plt.get_cmap("Greens")
        for idx, patch in enumerate(bp2["boxes"]):
            patch.set_facecolor(cmap2(0.30 + 0.55 * idx / max(1, len(experimentos) - 1)))
            patch.set_alpha(0.85)

        ax2.set_xlabel("Experimento")
        ax2.set_ylabel("Velocidad media por peatón (m/s)")
        ax2.set_title("(B) Dispersión de velocidades medias individuales por peatón")

        fig.suptitle(
            "Visualización 3: Diagramas de caja comparativos de velocidad y valores atípicos entre experimentos",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 4: Serie temporal de velocidad y suavizado ---

    def _vis_4_serie_temporal_velocidad(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        exp_fluido = seleccion[0]
        exp_cong = seleccion[-1]

        fig = plt.figure(figsize=(13.5, 8.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        ax_ind_1 = fig.add_subplot(gs[0, 0])
        ax_ind_2 = fig.add_subplot(gs[0, 1])
        ax_col = fig.add_subplot(gs[1, :])

        ventanas_comparar = sorted({5, contexto.ventana_suavizado, 25})
        colores_k = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

        for ax, exp_caso, titulo_caso in [
            (ax_ind_1, exp_fluido, "Régimen fluido"),
            (ax_ind_2, exp_cong, "Régimen congestionado (stop-and-go)"),
        ]:
            df_e = exp_caso.df_observaciones
            conteos = df_e.groupby("id_peaton").size()
            # Elegir un peatón con trayectoria representativa (cercana al percentil 75 de duración)
            objetivo_len = float(np.percentile(conteos.to_numpy(), 75))
            id_rep = int((conteos - objetivo_len).abs().idxmin())

            sub_p = df_e.loc[df_e["id_peaton"] == id_rep].copy().reset_index(drop=True)
            t_rel = sub_p["tiempo_s"].to_numpy(dtype=np.float64)
            t_rel = t_rel - t_rel[0]
            v_orig = sub_p["rapidez"].to_numpy(dtype=np.float64)

            ax.plot(
                t_rel,
                v_orig,
                color="#888888",
                lw=1.0,
                alpha=0.55,
                label="Señal original v_i",
            )
            for k_val, col_k in zip(ventanas_comparar, colores_k):
                v_suav = AnalisisEstadistico.media_movil_por_trayectoria(sub_p, ventana_k=k_val)
                estilo = "-" if k_val == contexto.ventana_suavizado else "--"
                grosor = 2.0 if k_val == contexto.ventana_suavizado else 1.4
                ax.plot(
                    t_rel,
                    v_suav,
                    color=col_k,
                    ls=estilo,
                    lw=grosor,
                    label=f"Media móvil k={k_val}",
                )

            ax.set_xlabel("Tiempo relativo de trayectoria t (s)")
            ax.set_ylabel("Rapidez (m/s)")
            ax.set_title(
                f"{titulo_caso}: {self._etiqueta_corta(exp_caso.nombre)} (Peatón ID={id_rep})"
            )
            ax.legend(loc="upper right")

        # Panel inferior: evolución temporal colectiva en el ROI central
        colores_exp = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        t_max_col = 0.0
        ventana_col = max(5, contexto.ventana_suavizado * 2)
        for exp, col in zip(seleccion, colores_exp):
            st = exp.df_serie_temporal
            if st.empty:
                continue
            st = st.sort_values("frame").set_index("frame")
            fps_exp = float(exp.resultados_colectivos.get("fps_usado", contexto.fps_por_defecto))
            v_serie = st["velocidad_media_area"].where(
                st["n_peatones_area"] >= self.MIN_PEATONES_SERIE_COLECTIVA
            )
            rango = np.arange(int(st.index.min()), int(st.index.max()) + 1)
            v_serie = v_serie.reindex(rango)
            v_area = v_serie.to_numpy(dtype=np.float64)
            t_s = (rango - rango[0]) / fps_exp
            v_area_suav = (
                v_serie.rolling(window=ventana_col, min_periods=ventana_col // 2 + 1)
                .mean()
                .to_numpy(dtype=np.float64, copy=True)
            )
            v_area_suav[~np.isfinite(v_area)] = np.nan
            validos = np.isfinite(v_area)
            if np.any(validos):
                t_max_col = max(t_max_col, float(t_s[validos][-1]))
            ax_col.plot(t_s, v_area, color=col, lw=0.6, alpha=0.22)
            ax_col.plot(
                t_s,
                v_area_suav,
                color=col,
                lw=1.9,
                label=f"{self._etiqueta_corta(exp.nombre)} (suavizada ROI)",
            )

        ax_col.set_xlim(0, t_max_col if t_max_col > 0 else 175)
        ax_col.set_ylim(0.0, 2.35)
        ax_col.set_xlabel("Tiempo desde inicio de ocupación del área central t (s)")
        ax_col.set_ylabel("Velocidad media instantánea en ROI (m/s)")
        ax_col.set_title(
            "Evolución temporal colectiva de la rapidez media en el área central "
            f"(frames con al menos {self.MIN_PEATONES_SERIE_COLECTIVA} peatones; "
            "trazo tenue: original, trazo grueso: suavizado)"
        )
        ax_col.legend(loc="upper right", ncol=2)

        fig.suptitle(
            "Visualización 4: Series temporales de velocidad original vs. suavizado por media móvil",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 5: Mapa de calor espacial ---

    def _vis_5_mapas_calor(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        nrows = len(seleccion)

        fig, axes = plt.subplots(
            nrows, 2, figsize=(13.5, 2.75 * nrows + 0.8), squeeze=False, constrained_layout=True
        )

        max_dens = max(
            (
                float(np.percentile(e.mapa_densidad_media, 99.5))
                for e in seleccion
                if e.mapa_densidad_media is not None and e.mapa_densidad_media.size > 0
            ),
            default=1.0,
        )
        max_dens = max(max_dens, 0.5)

        im_dens_ref = None
        for idx, exp in enumerate(seleccion):
            ax_obs = axes[idx][0]
            ax_den = axes[idx][1]
            ocup = exp.mapa_ocupacion
            dens = exp.mapa_densidad_media
            bx = exp.bordes_x_mapa
            by = exp.bordes_y_mapa
            if ocup is None or dens is None or bx is None or by is None:
                continue

            extent = [float(bx[0]), float(bx[-1]), float(by[0]), float(by[-1])]
            im_obs = ax_obs.imshow(
                ocup.T,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="YlOrBr",
                interpolation="nearest",
            )
            cbar_obs = fig.colorbar(im_obs, ax=ax_obs, fraction=0.035, pad=0.02)
            cbar_obs.set_label("Obs. acumuladas")

            im_dens = ax_den.imshow(
                dens.T,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="inferno",
                vmin=0.0,
                vmax=max_dens,
                interpolation="nearest",
            )
            im_dens_ref = im_dens
            cbar_den = fig.colorbar(im_dens, ax=ax_den, fraction=0.035, pad=0.02)
            cbar_den.set_label("ρ media (p/m²)")

            sentido = exp.metadatos.get("sentido_marcha", "")
            flecha = "Izq → Der" if sentido == "izquierda_a_derecha" else "Der → Izq"
            etq = self._etiqueta_corta(exp.nombre)
            b1 = exp.metadatos.get("b1_m", "?")
            b2 = exp.metadatos.get("b2_m", "?")

            for ax in (ax_obs, ax_den):
                ax.axvline(0.0, color="cyan", ls="--", lw=0.9, alpha=0.8)
                ax.set_ylabel("y (m)")
                if idx == nrows - 1:
                    ax.set_xlabel("Posición longitudinal x (m)")

            ax_obs.set_title(
                f"{etq} ({flecha}, b1={b1}, b2={b2} m) — Frec. acumulada [obs]",
                fontsize=10,
            )
            ax_den.set_title(
                f"{etq} — Densidad instantánea media [peatones/m²]",
                fontsize=10,
            )

        fig.suptitle(
            "Visualización 5: Mapas de calor espaciales en ROI [-4, 4] × [0, 5] m (Frecuencia acumulada vs. Densidad instantánea)",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 8: Comparación de flujo y densidad ---

    def _vis_8_flujo_y_densidad(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        df_c = resultados.df_comparacion_experimentos
        fig = plt.figure(figsize=(14.0, 8.5), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        ax_rv = fig.add_subplot(gs[0, 0])
        ax_rq = fig.add_subplot(gs[0, 1])
        ax_jt = fig.add_subplot(gs[1, :])

        # Nube de ventanas temporales simultáneas (condiciones compatibles en espacio y tiempo)
        ventanas_todas = [
            e.df_flujo_temporal
            for e in experimentos
            if not e.df_flujo_temporal.empty
        ]
        if ventanas_todas:
            df_w = pd.concat(ventanas_todas, ignore_index=True).dropna(
                subset=["densidad_media_ventana_pm2", "velocidad_media_ventana_ms"]
            )
            ax_rv.scatter(
                df_w["densidad_media_ventana_pm2"],
                df_w["velocidad_media_ventana_ms"],
                s=14,
                alpha=0.20,
                color="#7f7f7f",
                label="Ventanas locales Δt=5 s (ROI)",
            )
            ax_rq.scatter(
                df_w["densidad_media_ventana_pm2"],
                df_w["flujo_especifico_q_ventana_pms"],
                s=14,
                alpha=0.18,
                color="#1f77b4",
                label="q(t) = ρ(t)·v(t) por ventana",
            )

        if not df_c.empty:
            df_ord = df_c.sort_values("densidad_media_pm2")
            rho = df_ord["densidad_media_pm2"].to_numpy(dtype=np.float64)
            v_p = df_ord["vel_peaton_media_ms"].to_numpy(dtype=np.float64)
            v_i = df_ord["rapidez_inst_media_ms"].to_numpy(dtype=np.float64)
            js_cruce = df_ord["flujo_especifico_cruce_Js_pms"].to_numpy(dtype=np.float64)
            q_fund = df_ord["flujo_especifico_fundamental_q_pms"].to_numpy(dtype=np.float64)
            nombres = [self._etiqueta_corta(n) for n in df_ord["experimento"]]

            ax_rv.plot(
                rho, v_p, "o-", color="#d62728", lw=2.0, ms=6.5, label="Media por peatón (experimento)"
            )
            ax_rv.plot(
                rho, v_i, "s--", color="#1f77b4", lw=1.6, ms=5.5, label="Media instantánea pasos"
            )
            for x_val, y_val, etq in zip(rho, v_p, nombres):
                ax_rv.annotate(
                    etq.replace("Exp ", ""),
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=8,
                    fontweight="bold",
                )

            ax_rq.plot(
                rho,
                js_cruce,
                "o-",
                color="#2ca02c",
                lw=2.1,
                ms=6.5,
                label="Flujo específico de cruce J_s = J / W (x=0 m)",
            )
            ax_rq.plot(
                rho,
                q_fund,
                "D--",
                color="#ff7f0e",
                lw=1.9,
                ms=6.0,
                label="Relación fundamental q = ⟨ρ(t)·v(t)⟩ (ROI)",
            )
            for x_val, y_val, etq in zip(rho, js_cruce, nombres):
                ax_rq.annotate(
                    etq.replace("Exp ", ""),
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=8,
                    fontweight="bold",
                )

        ax_rv.set_xlabel("Densidad peatonal ρ (peatones/m²)")
        ax_rv.set_ylabel("Velocidad de desplazamiento v (m/s)")
        ax_rv.set_title("(A) Relación fundamental Velocidad vs. Densidad")
        ax_rv.legend(loc="upper right")

        ax_rq.set_xlabel("Densidad peatonal ρ (peatones/m²)")
        ax_rq.set_ylabel("Flujo específico [peatones/(m·s)]")
        ax_rq.set_title("(B) Flujo específico medido por cruces (J/W) vs. Relación fundamental (q = ρv)")
        ax_rq.legend(loc="upper left")

        # Panel C: Evolución temporal del flujo de cruce J(t)
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        for exp, col in zip(seleccion, colores):
            ft = exp.df_flujo_temporal
            if ft.empty:
                continue
            ax_jt.plot(
                ft["t_relativo_s"],
                ft["flujo_J_ps"],
                "o-",
                color=col,
                lw=1.7,
                ms=3.5,
                alpha=0.88,
                label=(
                    f"{self._etiqueta_corta(exp.nombre)} "
                    f"(J global = {exp.resultados_colectivos.get('flujo_peatonal', 0):.2f} p/s)"
                ),
            )

        ax_jt.set_xlim(0, 185)
        ax_jt.set_xlabel("Tiempo relativo desde el primer cruce t (s)")
        ax_jt.set_ylabel("Flujo de cruce J(t) = N/Δt (peatones/s)")
        ax_jt.set_title(
            f"(C) Evolución temporal del flujo peatonal de cruce en x = {contexto.x_linea_flujo:.1f} m (ventanas Δt = {contexto.ventana_flujo_s:.1f} s)"
        )
        ax_jt.legend(loc="upper right", ncol=2)

        fig.suptitle(
            "Visualización 8: Diagramas fundamentales y comparación colectiva de flujo y densidad peatonal",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 6: Espaciamiento frente a velocidad con curvas ajustadas ---

    def _vis_6_espaciamiento_vs_velocidad(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        df_s = resultados.df_espaciamiento
        mod = resultados.resultados_modelos
        if df_s.empty or not mod:
            return

        from stages.modelado import ModeladoMatematico

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), constrained_layout=True)

        s_all = df_s["s_10_m"].to_numpy(dtype=np.float64)
        v_all = df_s["rapidez_ms"].to_numpy(dtype=np.float64)

        # Submuestreo estratificado para que el scatter sea nítido y liviano
        n_max_pts = 18000
        if len(s_all) > n_max_pts:
            idx_m = np.linspace(0, len(s_all) - 1, n_max_pts, dtype=int)
            s_plot, v_plot = s_all[idx_m], v_all[idx_m]
        else:
            s_plot, v_plot = s_all, v_all

        ax1.scatter(
            s_plot,
            v_plot,
            s=6,
            alpha=0.10,
            color="#7f7f7f",
            rasterized=True,
            label="Observaciones (s̄₁₀, vᵢ)",
        )

        # Medias agrupadas por intervalos de espaciamiento (tendencia empírica)
        s_max_plot = float(np.percentile(s_all, 99.5))
        bins_s = np.linspace(float(np.min(s_all)), s_max_plot, 28)
        idx_b = np.digitize(s_all, bins_s) - 1
        s_bin_c, v_bin_m, v_bin_std = [], [], []
        for b in range(len(bins_s) - 1):
            m = idx_b == b
            if np.sum(m) >= 30:
                s_bin_c.append(0.5 * (bins_s[b] + bins_s[b + 1]))
                v_bin_m.append(float(np.mean(v_all[m])))
                v_bin_std.append(float(np.std(v_all[m])))

        if s_bin_c:
            ax1.errorbar(
                s_bin_c,
                v_bin_m,
                yerr=v_bin_std,
                fmt="o",
                color="#111111",
                ecolor="#555555",
                elinewidth=0.9,
                capsize=2,
                markersize=4.2,
                zorder=4,
                label="Media ± 1σ por intervalo de s̄₁₀",
            )

        s_grid = np.linspace(max(0.15, float(np.min(s_all))), s_max_plot, 300)
        p_lin = mod["global_lineal"]["popt"]
        p_wei = mod["global_weidmann"]["popt"]
        df_met = mod.get("df_metricas", pd.DataFrame())
        r2_lin = float(
            df_met.loc[(df_met["alcance"] == "GLOBAL") & (df_met["modelo"] == "Lineal"), "r2_ajuste_completo"].iloc[0]
        ) if not df_met.empty else np.nan
        r2_wei = float(
            df_met.loc[(df_met["alcance"] == "GLOBAL") & (df_met["modelo"] == "Weidmann"), "r2_ajuste_completo"].iloc[0]
        ) if not df_met.empty else np.nan

        ax1.plot(
            s_grid,
            ModeladoMatematico.modelo_lineal(s_grid, *p_lin),
            "--",
            color="#d62728",
            lw=2.2,
            zorder=5,
            label=f"Lineal: v = {p_lin[0]:.2f} + {p_lin[1]:.2f}·s̄₁₀ (R²={r2_lin:.3f})",
        )
        ax1.plot(
            s_grid,
            ModeladoMatematico.modelo_weidmann(s_grid, *p_wei),
            "-",
            color="#1f77b4",
            lw=2.5,
            zorder=6,
            label=(
                f"Weidmann: v₀={p_wei[0]:.2f} m/s, T={p_wei[1]:.2f} s, "
                f"l={p_wei[2]:.2f} m (R²={r2_wei:.3f})"
            ),
        )
        ax1.axhline(p_wei[0], color="#1f77b4", ls=":", lw=1.1, alpha=0.8, label=f"Asíntota v₀ = {p_wei[0]:.2f} m/s")
        ax1.set_xlim(0.2, s_max_plot)
        ax1.set_ylim(0.0, 2.5)
        ax1.set_xlabel("Espaciamiento medio a K=10 vecinos s̄₁₀ (m)")
        ax1.set_ylabel("Rapidez instantánea v (m/s)")
        ax1.set_title("(A) Ajuste global sobre todos los ensayos (Lineal vs. Weidmann)")
        ax1.legend(loc="lower right")

        # Panel B: Curvas de tendencia empírica por régimen experimental
        seleccion = self._seleccionar_representativos(experimentos, cantidad=4)
        colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        for exp, col in zip(seleccion, colores):
            sub_e = df_s.loc[df_s["experimento"] == exp.nombre]
            if sub_e.empty:
                continue
            se_arr = sub_e["s_10_m"].to_numpy(dtype=np.float64)
            ve_arr = sub_e["rapidez_ms"].to_numpy(dtype=np.float64)
            ax2.scatter(se_arr[::15], ve_arr[::15], s=8, alpha=0.14, color=col, rasterized=True)

            b_e = np.linspace(float(np.percentile(se_arr, 2)), float(np.percentile(se_arr, 98)), 14)
            ib = np.digitize(se_arr, b_e) - 1
            xc, yc = [], []
            for j in range(len(b_e) - 1):
                mj = ib == j
                if np.sum(mj) >= 15:
                    xc.append(0.5 * (b_e[j] + b_e[j + 1]))
                    yc.append(float(np.mean(ve_arr[mj])))
            if xc:
                ax2.plot(
                    xc,
                    yc,
                    "o-",
                    color=col,
                    lw=2.0,
                    ms=4.5,
                    label=f"{self._etiqueta_corta(exp.nombre)} (⟨s̄₁₀⟩={np.mean(se_arr):.2f} m)",
                )

        ax2.plot(
            s_grid,
            ModeladoMatematico.modelo_weidmann(s_grid, *p_wei),
            "k--",
            lw=1.8,
            label="Curva Weidmann global",
        )
        ax2.set_xlim(0.2, s_max_plot)
        ax2.set_ylim(0.0, 2.5)
        ax2.set_xlabel("Espaciamiento medio a K=10 vecinos s̄₁₀ (m)")
        ax2.set_ylabel("Rapidez instantánea v (m/s)")
        ax2.set_title("(B) Comportamiento por régimen experimental frente al modelo global")
        ax2.legend(loc="lower right")

        fig.suptitle(
            "Visualización 6: Relación espaciamiento local (s̄₁₀) frente a velocidad y curvas ajustadas",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)

    # --- Visualización 7: Gráfico de residuos ---

    def _vis_7_grafico_residuos(
        self,
        experimentos: list[Experimento],
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
        ruta: Path,
    ) -> None:
        df_s = resultados.df_espaciamiento
        if df_s.empty or "residuo_lineal_ms" not in df_s.columns:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.2), constrained_layout=True)

        s_all = df_s["s_10_m"].to_numpy(dtype=np.float64)
        e_lin = df_s["residuo_lineal_ms"].to_numpy(dtype=np.float64)
        e_wei = df_s["residuo_weidmann_ms"].to_numpy(dtype=np.float64)

        s_max_plot = float(np.percentile(s_all, 99.5))
        n_max_pts = 16000
        if len(s_all) > n_max_pts:
            idx_m = np.linspace(0, len(s_all) - 1, n_max_pts, dtype=int)
            s_p, el_p, ew_p = s_all[idx_m], e_lin[idx_m], e_wei[idx_m]
        else:
            s_p, el_p, ew_p = s_all, e_lin, e_wei

        bins_s = np.linspace(float(np.min(s_all)), s_max_plot, 26)
        idx_b = np.digitize(s_all, bins_s) - 1

        for col_idx, (e_full, e_plot, nombre_mod, color) in enumerate(
            [
                (e_lin, el_p, "Modelo Lineal", "#d62728"),
                (e_wei, ew_p, "Modelo de Weidmann", "#1f77b4"),
            ]
        ):
            ax_sc = axes[0][col_idx]
            ax_hi = axes[1][col_idx]

            ax_sc.scatter(
                s_p,
                e_plot,
                s=6,
                alpha=0.10,
                color=color,
                rasterized=True,
                label="Residuos eᵢ = vᵢ - v̂ᵢ",
            )
            ax_sc.axhline(0.0, color="#111111", lw=1.4, ls="--", label="Referencia e = 0")

            # Sesgo medio local y banda +-1 sigma por tramo de espaciamiento (heterocedasticidad)
            bc, bm, bstd = [], [], []
            for b in range(len(bins_s) - 1):
                m = idx_b == b
                if np.sum(m) >= 30:
                    bc.append(0.5 * (bins_s[b] + bins_s[b + 1]))
                    bm.append(float(np.mean(e_full[m])))
                    bstd.append(float(np.std(e_full[m])))
            if bc:
                bc_a, bm_a, bstd_a = np.array(bc), np.array(bm), np.array(bstd)
                ax_sc.plot(bc_a, bm_a, "o-", color="#111111", lw=1.8, ms=4, label="Sesgo medio local")
                ax_sc.fill_between(
                    bc_a,
                    bm_a - bstd_a,
                    bm_a + bstd_a,
                    color="#333333",
                    alpha=0.16,
                    label="Banda ±1σ local",
                )

            rmse = float(np.sqrt(np.mean(e_full**2)))
            ax_sc.set_xlim(0.2, s_max_plot)
            ax_sc.set_ylim(-1.35, 1.35)
            ax_sc.set_xlabel("Espaciamiento medio s̄₁₀ (m)")
            ax_sc.set_ylabel("Residuo eᵢ = vᵢ - v̂ᵢ (m/s)")
            ax_sc.set_title(f"Residuos vs. Espaciamiento — {nombre_mod} (RMSE={rmse:.4f} m/s)")
            ax_sc.legend(loc="upper right")

            # Fila inferior: distribución de residuos (simetría / sesgo)
            ax_hi.hist(
                e_full[(e_full >= -1.5) & (e_full <= 1.5)],
                bins=60,
                density=True,
                color=color,
                alpha=0.55,
                edgecolor="white",
            )
            ax_hi.axvline(0.0, color="#111111", lw=1.4, ls="--")
            ax_hi.axvline(float(np.mean(e_full)), color="#ff7f0e", lw=1.6, ls="-", label=f"Media={np.mean(e_full):.4f} m/s")
            ax_hi.set_xlim(-1.35, 1.35)
            ax_hi.set_xlabel("Residuo eᵢ (m/s)")
            ax_hi.set_ylabel("Densidad")
            ax_hi.set_title(f"Distribución de errores — {nombre_mod} (σ={np.std(e_full):.4f} m/s)")
            ax_hi.legend(loc="upper right")

        fig.suptitle(
            "Visualización 7: Diagnóstico de residuos, sesgo sistemático y dispersión de los modelos",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(ruta, dpi=self.DPI_EXPORTACION)
        plt.close(fig)
