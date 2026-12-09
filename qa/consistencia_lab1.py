"""Verificación de consistencia numérica entre los resultados del Laboratorio 1 y del Laboratorio 2."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FPS_LAB1 = 25.0
TOLERANCIA_RELATIVA = 1e-9

COLUMNAS_VELOCIDAD = {
    "velocidad_media",
    "velocidad_maxima",
    "flujo_peatonal",
    "flujo_especifico",
    "flujo_especifico_teorico",
}
COLUMNAS_TIEMPO = {"tiempo_medio", "tiempo_total", "tiempo_detenido_s", "intervalo_flujo_s"}
COLUMNAS_OMITIDAS = {"fps_usado"}

TABLAS = {
    "resumen_experimentos.csv": ["experimento"],
    "resultados_individuales.csv": ["experimento", "id_peaton"],
    "densidad_flujo.csv": ["experimento"],
    "resultados_zonas.csv": ["experimento", "zona"],
}

CAUSAS = {
    "densidad_media": "Lab 2 excluye registros fuera del ancho físico y en [0, 5] m",
    "densidad_maxima": "Lab 2 excluye registros fuera del ancho físico y en [0, 5] m",
    "flujo_especifico_teorico": "Hereda la diferencia de densidad_media",
    "correlacion_densidad_velocidad": "Exclusión y en [0, 5] m y rapidez por diferencias hacia adelante",
    "cant_detenciones": "Umbral de 0.2 m/s aplicado a velocidades con FPS corregido",
    "tiempo_detenido_s": "Umbral de 0.2 m/s aplicado a velocidades con FPS corregido",
    "porcentaje_detenido": "Umbral de 0.2 m/s aplicado a velocidades con FPS corregido",
}


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compara los resultados del Laboratorio 2 con los del Laboratorio 1."
    )
    base = Path(__file__).resolve().parent
    parser.add_argument("--lab1", type=Path, default=base / "referencia_lab1")
    parser.add_argument("--lab2", type=Path, default=base.parent / "results")
    parser.add_argument("--salida", type=Path, default=base / "consistencia_lab1.csv")
    return parser


def comparar_tabla(
    nombre: str, claves: list[str], ruta_lab1: Path, ruta_lab2: Path, fps_lab2: pd.Series
) -> list[dict]:
    lab1 = pd.read_csv(ruta_lab1 / nombre).set_index(claves)
    lab2 = pd.read_csv(ruta_lab2 / nombre).set_index(claves).reindex(lab1.index)
    experimentos = lab1.index.get_level_values("experimento")
    escala = (FPS_LAB1 / fps_lab2).reindex(experimentos).to_numpy(dtype=np.float64)

    filas = []
    for columna in lab1.columns:
        if columna in COLUMNAS_OMITIDAS or columna not in lab2.columns:
            continue
        if not pd.api.types.is_numeric_dtype(lab1[columna]):
            continue
        v1 = lab1[columna].to_numpy(dtype=np.float64)
        v2 = lab2[columna].to_numpy(dtype=np.float64)
        if columna in COLUMNAS_VELOCIDAD:
            v2 = v2 * escala
            ajuste = "x 25/FPS"
        elif columna in COLUMNAS_TIEMPO:
            v2 = v2 / escala
            ajuste = "x FPS/25"
        else:
            ajuste = "ninguno"

        validos = np.isfinite(v1) & np.isfinite(v2)
        error = np.abs(v1 - v2) / np.maximum(np.maximum(np.abs(v1), np.abs(v2)), 1e-12)
        difiere = validos & (error > TOLERANCIA_RELATIVA)
        exps_difieren = sorted(set(experimentos[difiere]))
        filas.append(
            {
                "tabla": nombre,
                "columna": columna,
                "ajuste_fps": ajuste,
                "n_comparados": int(validos.sum()),
                "n_difieren": int(difiere.sum()),
                "error_relativo_max": float(error[validos].max()) if validos.any() else np.nan,
                "experimentos_con_diferencia": ";".join(e.replace("uni_corr_500_", "") for e in exps_difieren),
                "estado": "coincide" if not difiere.any() else "difiere",
                "causa": CAUSAS.get(columna, "") if difiere.any() else "",
            }
        )
    return filas


def main() -> int:
    cfg = crear_parser().parse_args()
    fps_lab2 = (
        pd.read_csv(cfg.lab2 / "resumen_experimentos.csv").set_index("experimento")["fps_usado"]
    )
    filas = []
    for nombre, claves in TABLAS.items():
        filas.extend(comparar_tabla(nombre, claves, cfg.lab1, cfg.lab2, fps_lab2))

    df = pd.DataFrame(filas)
    df.to_csv(cfg.salida, index=False, float_format="%.3e", lineterminator="\n")

    sin_causa = df.loc[(df["estado"] == "difiere") & (df["causa"] == "")]
    print(f"Columnas comparadas: {len(df)}")
    print(f"Coinciden (tolerancia relativa {TOLERANCIA_RELATIVA:g}): {(df['estado'] == 'coincide').sum()}")
    print(f"Difieren con causa documentada: {((df['estado'] == 'difiere') & (df['causa'] != '')).sum()}")
    print(f"Difieren sin causa documentada: {len(sin_causa)}")
    print(f"Detalle exportado en: {cfg.salida}")
    return 1 if len(sin_causa) else 0


if __name__ == "__main__":
    raise SystemExit(main())
