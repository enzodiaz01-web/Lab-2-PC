# Laboratorio 2: Análisis Numérico y Modelado de Dinámica Peatonal

## Asignatura: Programación Científica
**Profesor:** Cristhian A. Rabi R. (`cristhian.rabi@ce.ucn.cl`)

## Integrantes
- Enzo Díaz
- Matías Alquinta
- Daniel Robles

---

## Descripción del Proyecto

Extensión modular y reproducible del pipeline científico desarrollado en el **Laboratorio 1** para el análisis cuantitativo de dinámica peatonal sobre los 9 experimentos en corredor cerrado del *Forschungszentrum Jülich* (`uni_corr_500_01` a `uni_corr_500_09`, ~2.65 millones de observaciones registradas con PeTrack).

El sistema conserva la arquitectura orientada a objetos basada en etapas desacopladas (`EtapaPipeline`, `Pipeline`, `ContextoPipeline`) e incorpora procesamiento tabular con **Pandas**, cálculos cinemáticos y espaciales vectorizados con **NumPy**, análisis estadístico descriptivo, identificación y clasificación de valores atípicos mediante **IQR**, suavizado temporal por media móvil causal, evaluación de flujo de cruce ($J = N/\Delta t$) frente a la relación fundamental ($q = \rho v$), cálculo del espaciamiento local $ar{s}_{10}$ con `scipy.spatial.cKDTree`, ajuste y validación de los modelos lineal y de Weidmann con `scipy.optimize.curve_fit`, generación automática de visualizaciones científicas con **Matplotlib** y exportación reproducible desde línea de comandos en Linux.

---

## Arquitectura y Estructura del Proyecto

```text
├── data/                           # Registros experimentales PeTrack (.txt)
├── models/                         # Entidades del dominio (POO)
│   ├── observacion.py              # Registro puntual (id_peaton, frame, x, y, z)
│   ├── trayectoria.py              # Trayectoria individual (métodos Lab 1 y vectorizados NumPy)
│   ├── experimento.py              # Contenedor del ensayo (DataFrames, grillas 2D y métricas)
│   └── resultado_analisis.py       # Resultados consolidados, benchmarks y puntos de extensión SciPy
├── pipeline/                       # Infraestructura de ejecución secuencial
│   ├── contexto.py                 # Parámetros reproducibles de configuración (ContextoPipeline)
│   ├── etapa.py                    # Interfaz genérica abstracta EtapaPipeline[Entrada, Salida]
│   └── pipeline.py                 # Coordinador secuencial con trazabilidad temporal y manejo de errores
├── stages/                         # Etapas modulares de procesamiento científico
│   ├── carga.py                    # Ingestión tabular Pandas y parseo de encabezados PeTrack (FPS/unidades)
│   ├── preparacion.py              # Validación, orden temporal, deduplicación y control geométrico
│   ├── individual.py               # Cinemática vectorizada NumPy (d_i, v_i, a_i^(t)) y benchmark vs. Lab 1
│   ├── estadistica.py              # Estadísticos descriptivos, clasificación IQR y media móvil causal
│   ├── espacial.py                 # Grillas 2D NumPy (ocupación vs. densidad), flujo J(t) y q = rho*v
│   ├── colectivo.py                # Síntesis y comparación cuantitativa inter-experimento
│   ├── modelado.py                 # Vecinos K=10 (cKDTree), ajustes Lineal/Weidmann, IC95% y validación
│   ├── visualizacion.py            # Generación automática de visualizaciones científicas (Matplotlib)
│   └── exportacion.py              # Exportación de tablas CSV, configuración JSON y datos validados
├── informe/                        # Redacción técnica del informe (LaTeX y Markdown)
├── qa/                             # Control de calidad: consistencia numérica frente al Laboratorio 1
├── results/                        # Artefactos y gráficos generados automáticamente por el pipeline
├── requirements.txt                # Declaración explícita de dependencias científicas
└── main.py                         # Interfaz de línea de comandos (CLI) con argparse
```

---

## Requisitos e Instalación en Linux

- **Sistema Operativo:** Linux (Ubuntu/Debian/Fedora o entorno compatible POSIX).
- **Lenguaje:** Python 3.10 o superior (`python3 --version`).
- **Bibliotecas científicas requeridas:** `numpy`, `pandas`, `matplotlib`, `scipy`, `seaborn` (declaradas en `requirements.txt`).

### Instalación paso a paso (Linux)

```bash
# 1. Clonar el repositorio e ingresar al directorio del proyecto
git clone https://github.com/enzodiaz01-web/Lab-2-PC.git
cd Lab-2-PC

# 2. Crear y activar un entorno virtual aislado
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar las dependencias declaradas
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Ejecución Reproducible desde Terminal

Para ejecutar el pipeline completo de forma automática y generar todos los datos validados, tablas estadísticas, benchmarks y visualizaciones científicas:

```bash
python3 main.py --input ./data --output ./results
```

### Opciones adicionales de configuración (CLI)

El script `main.py` expone parámetros configurables que quedan registrados automáticamente en `results/configuracion_ejecucion.json`:

```bash
python3 main.py \
  --input ./data \
  --output ./results \
  --ventana-suavizado 9 \
  --ventana-flujo 5.0 \
  --bins-x 32 \
  --bins-y 20 \
  --benchmark-reps 5 \
  --formato-graficos png
```

- `--input`: Ruta a un directorio con archivos `.txt` o a un archivo individual (por defecto: `./data`).
- `--output`: Directorio donde se exportan los CSV, JSON y gráficos (por defecto: `./results`).
- `--fps`: Fuerza una frecuencia de muestreo fija. Si se omite (recomendado), el sistema extrae automáticamente el `framerate` declarado en el encabezado PeTrack de cada archivo (`16 FPS` en `01` y `03`–`09`; `25 FPS` en `02`).
- `--ventana-suavizado`: Tamaño de ventana $k$ para la media móvil causal por trayectoria (por defecto: `9`).
- `--ventana-flujo`: Intervalo temporal $\Delta t$ en segundos para evaluar la evolución del flujo de cruce $J(t)$ (por defecto: `5.0`).
- `--bins-x`, `--bins-y`: Resolución de la cuadrícula espacial 2D en el área central $[-4, 4] \times [0, 5]\text{ m}$ (por defecto: `32x20`, celdas de $0.25 \times 0.25\text{ m}$).
- `--benchmark-reps`: Número de mediciones repetidas para comparar el cálculo iterativo del Lab 1 frente a la versión vectorizada con NumPy (por defecto: `5`).
- `--formato-graficos`: Formato de exportación de figuras científicas (`png` o `svg`).
- `--omitir-datos-validados`: Omite la escritura de los CSV individuales de observaciones validadas en `results/datos_validados/` para ejecuciones rápidas.

---

## Resultados Generados Automáticamente (`./results`)

| Archivo / Directorio | Descripción |
| :--- | :--- |
| `datos_validados/*_validado.csv` | Observaciones validadas y enriquecidas ($d_i, \Delta t_i, v_i, a^{(t)}_i, \bar{v}_i$, bandera IQR). |
| `reporte_validacion.csv` | Auditoría completa de limpieza, FPS, unidades, bordes y exclusiones por experimento. |
| `resultados_individuales.csv` | Indicadores cinemáticos, eficiencia, detenciones y estadísticos por peatón. |
| `estadisticos_velocidad.csv` | Media, mediana, mín, máx, varianza, DE, $Q_1, Q_3$, IQR, $P_{10}, P_{90}$ (instantánea y por peatón). |
| `analisis_atipicos_iqr.csv` | Umbrales IQR y clasificación física de valores atípicos (legítimos, excepcionales, error óptico). |
| `benchmark_vectorizacion.csv` | Tiempos de ejecución (media, mediana, DE), *speedup* ($\sim 63\times$) y error numérico máximo ($< 10^{-12}$). |
| `series_temporales_experimentos.csv` | Evolución por frame de $\rho(t)$, $v(t)$ y flujo específico fundamental $q(t) = \rho(t)v(t)$. |
| `evolucion_flujo_temporal.csv` | Evolución por ventanas de flujo de cruce $J(t) = N/\Delta t$ y variables simultáneas en ROI. |
| `mapas_calor_espaciales.csv` | Cuadrícula 2D con frecuencia acumulada de observaciones, densidad instantánea media y velocidad. |
| `comparacion_experimentos.csv` | Tabla síntesis multi-experimento de velocidad, dispersión, densidad, eficiencia, flujo, $ar{s}_{10}$ y resultados de los modelos por experimento. |
| `espaciamiento_vecinos_s10.csv` | Pares $(ar{s}_{10}, v)$ por peatón y frame con predicciones y residuos de ambos modelos (no versionado por tamaño). |
| `modelos_parametros.csv` | Parámetros estimados, error estándar, $IC_{95\%}$ y bandera `en_cota` (global y por experimento). |
| `modelos_metricas.csv` | MSE, RMSE y $R^2$ en ajuste completo, entrenamiento y prueba temporal (75/25). |
| `modelos_validacion_experimentos.csv` | Validación dejando un experimento completo fuera (requiere al menos 3 experimentos). |
| `resumen_experimentos.csv`, `densidad_flujo.csv`, `resultados_zonas.csv`, `comparacion.json` | Reportes compatibles con la estructura base del Laboratorio 1. |
| `configuracion_ejecucion.json` | Metadatos de reproducibilidad (parámetros CLI, versiones de bibliotecas y rutas generadas). |
| `graficos/01_*.png` .. `08_*.png` | Visualizaciones científicas generadas automáticamente con Matplotlib. |

---

## Control de Calidad y Consistencia con el Laboratorio 1

La carpeta `qa/` contiene una copia de los resultados del Laboratorio 1 (`qa/referencia_lab1/`) y un script que los compara con los del Laboratorio 2, reescalando las magnitudes que dependen del tiempo (el Laboratorio 1 usaba 25 FPS para todos los archivos):

```bash
python3 qa/consistencia_lab1.py
```

El detalle queda en `qa/consistencia_lab1.csv`. El script termina con código distinto de cero si aparece alguna diferencia sin causa documentada. Las diferencias esperadas son tres: la densidad en `04`, `05` y `09` (el Laboratorio 2 excluye registros fuera del ancho físico del corredor), las detenciones (el umbral de 0.2 m/s se aplica a velocidades con el FPS corregido) y la correlación densidad--velocidad.
