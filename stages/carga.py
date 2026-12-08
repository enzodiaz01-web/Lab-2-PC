"""Etapa de carga tabular y extracción de metadatos experimentales mediante Pandas."""

import re
from pathlib import Path
from typing import Any

import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

# Condiciones geométricas documentadas del montaje Forschungszentrum Jülich (Corridor 500)
METADATOS_MONTAJE: dict[str, dict[str, Any]] = {
    "uni_corr_500_01": {"b1_m": 1.00, "b2_m": 5.00, "montaje": "Guía entrada 1.0 m, salida libre 5.0 m"},
    "uni_corr_500_02": {"b1_m": 2.00, "b2_m": 5.00, "montaje": "Guía entrada 2.0 m, salida libre 5.0 m"},
    "uni_corr_500_03": {"b1_m": 5.00, "b2_m": 3.00, "montaje": "Entrada 5.0 m, salida restringida 3.0 m"},
    "uni_corr_500_04": {"b1_m": 4.00, "b2_m": 5.00, "montaje": "Entrada reducida 4.0 m, salida 5.0 m"},
    "uni_corr_500_05": {"b1_m": 5.00, "b2_m": 5.00, "montaje": "Corredor abierto 5.0 m x 5.0 m"},
    "uni_corr_500_06": {"b1_m": 4.00, "b2_m": 5.00, "montaje": "Réplica flujo intermedio (4.0 m -> 5.0 m)"},
    "uni_corr_500_07": {"b1_m": 5.00, "b2_m": 3.00, "montaje": "Entrada 5.0 m, salida restringida 3.0 m"},
    "uni_corr_500_08": {"b1_m": 2.00, "b2_m": 5.00, "montaje": "Entrada 2.0 m, salida ampliada 5.0 m"},
    "uni_corr_500_09": {"b1_m": 5.00, "b2_m": 1.00, "montaje": "Cuello de botella severo (salida 1.0 m / 0.6 m)"},
}

PATRON_FPS = re.compile(r"framerate:\s*([\d.]+)\s*fps", re.IGNORECASE)
PATRON_PROYECTO = re.compile(r"PeTrack project:\s*(.+)", re.IGNORECASE)
PATRON_UNIDADES = re.compile(r"x/([a-zA-Z]+)\s+y/([a-zA-Z]+)\s+z/([a-zA-Z]+)", re.IGNORECASE)


class CargaExperimentos(EtapaPipeline[None, list[Experimento]]):
    """Carga los archivos experimentales PeTrack (.txt) en DataFrames de Pandas."""

    COLUMNAS = ["id_peaton", "frame", "x", "y", "z"]

    def ejecutar(
        self,
        entrada: None,
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Carga los experimentos desde un archivo o directorio configurado."""
        ruta_datos = Path(contexto.ruta_entrada)
        return self._cargar_experimentos(ruta_datos, contexto)

    def _cargar_experimentos(
        self,
        ruta_entrada: Path,
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        if not ruta_entrada.exists():
            raise FileNotFoundError(f"La ruta de entrada especificada no existe: {ruta_entrada}")

        if ruta_entrada.is_file():
            archivos_txt = [ruta_entrada]
        else:
            archivos_txt = sorted(ruta_entrada.glob("*.txt"))

        if not archivos_txt:
            raise ValueError(f"No se encontraron archivos experimentales (.txt) en: {ruta_entrada}")

        experimentos: list[Experimento] = []
        for archivo in archivos_txt:
            experimentos.append(self._cargar_archivo(archivo, contexto))

        return experimentos

    def _cargar_archivo(self, archivo: Path, contexto: ContextoPipeline) -> Experimento:
        nombre_exp = archivo.stem
        metadatos = self._extraer_metadatos_encabezado(archivo, contexto.fps_por_defecto)
        if nombre_exp in METADATOS_MONTAJE:
            metadatos.update(METADATOS_MONTAJE[nombre_exp])

        # Contar líneas totales de datos (no vacías y sin '#') para detectar filas malformadas
        lineas_datos_archivo = 0
        with archivo.open("r", encoding="utf-8") as fh:
            for linea in fh:
                limpia = linea.strip()
                if limpia and not limpia.startswith("#"):
                    lineas_datos_archivo += 1

        df = pd.read_csv(
            archivo,
            sep=r"\s+",
            comment="#",
            header=None,
            names=self.COLUMNAS,
            usecols=range(len(self.COLUMNAS)),
            on_bad_lines="skip",
            encoding="utf-8",
        )

        # Coerción numérica segura para capturar cualquier token corrupto como NaN
        for col in self.COLUMNAS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Conversión de unidades espaciales a metros (m) en caso de archivos en cm
        factor_escala = float(metadatos.get("factor_a_metros", 1.0))
        if factor_escala != 1.0:
            df[["x", "y", "z"]] = df[["x", "y", "z"]] * factor_escala

        fps_archivo = float(metadatos["fps_archivo"])
        fps_efectivo = (
            float(contexto.fps)
            if (contexto.fps is not None and contexto.fps > 0)
            else fps_archivo
        )
        metadatos["fps_efectivo"] = fps_efectivo
        metadatos["lineas_datos_archivo"] = lineas_datos_archivo
        metadatos["filas_malformadas_omitidas"] = max(0, lineas_datos_archivo - len(df))

        experimento = Experimento(
            nombre=nombre_exp,
            metadatos=metadatos,
            df_crudo=df,
        )
        experimento.resultados_colectivos["fps_archivo"] = fps_archivo
        experimento.resultados_colectivos["fps_usado"] = fps_efectivo
        return experimento

    def _extraer_metadatos_encabezado(
        self,
        archivo: Path,
        fps_defecto: float,
    ) -> dict[str, Any]:
        fps_detectado: float | None = None
        proyecto = ""
        unidades = ("m", "m", "m")

        with archivo.open("r", encoding="utf-8") as fh:
            for linea in fh:
                limpia = linea.strip()
                if not limpia:
                    continue
                if not limpia.startswith("#"):
                    break

                m_fps = PATRON_FPS.search(limpia)
                if m_fps:
                    fps_detectado = float(m_fps.group(1))

                m_proj = PATRON_PROYECTO.search(limpia)
                if m_proj:
                    proyecto = m_proj.group(1).strip()

                m_uni = PATRON_UNIDADES.search(limpia)
                if m_uni:
                    unidades = (
                        m_uni.group(1).lower(),
                        m_uni.group(2).lower(),
                        m_uni.group(3).lower(),
                    )

        unidad_base = unidades[0]
        factor_a_metros = 0.01 if unidad_base == "cm" else 1.0

        return {
            "archivo": archivo.name,
            "proyecto_petrack": proyecto or archivo.stem,
            "fps_archivo": fps_detectado if (fps_detectado and fps_detectado > 0) else fps_defecto,
            "fps_declarado_en_header": fps_detectado is not None,
            "unidad_original": unidad_base,
            "unidad_normalizada": "m",
            "factor_a_metros": factor_a_metros,
        }
