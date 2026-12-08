# Laboratorio 2 — Análisis Numérico y Modelado de Dinámica Peatonal
**Curso:** Programación Científica — Universidad Católica del Norte  
**Profesor:** Cristhian A. Rabi R.  
**Integrantes:** Enzo Díaz, Matías Alquinta, Daniel Robles  

> **Alcance de este documento (Persona 1):** Redacción técnica completa y sustentada en datos reales de las **Secciones 1 (Introducción), 2 (Datos y metodología), 3 (Análisis estadístico y visualización) y 5 (Análisis de flujo y comparación de experimentos)**, junto con referencias bibliográficas base y marcadores de integración para la Sección 4 (*Modelado matemático con SciPy*) y Sección 6 (*Discusión y conclusiones*).

---

## 1. Introducción

El estudio cuantitativo de la dinámica peatonal constituye un eje fundamental para la ingeniería de transporte, el diseño de infraestructura pública y la gestión de seguridad en evacuaciones de emergencia. A escala microscópica, cada peatón adapta continuamente su rapidez y dirección en función de su velocidad deseada, las restricciones geométricas del recinto y el espacio físico disponible respecto de sus vecinos inmediatos. A escala macroscópica, la superposición de estas interacciones locales da origen a fenómenos colectivos emergentes y no lineales: autoorganización en carriles de marcha, ondas de detención y arranque (*stop-and-go*), formación de arcos de atascamiento frente a estrechamientos y colapsos abruptos de la capacidad de descarga cuando la densidad supera un umbral crítico (Weidmann, 1993; Seyfried et al., 2005).

En el Laboratorio 1 se construyó un primer *pipeline* orientado a objetos utilizando exclusivamente la biblioteca estándar de Python para reconstruir trayectorias individuales y estimar métricas base de distancia, velocidad, eficiencia espacial, densidad y flujo sobre nueve ensayos experimentales en un corredor cerrado. Sin embargo, el análisis riguroso de más de $2.64\text{ millones}$ de registros espacio-temporales exige trascender el procesamiento iterativo escalar e incorporar bibliotecas especializadas de computación científica (**Pandas**, **NumPy**, **Matplotlib** y **SciPy**) que permitan validar exhaustivamente la calidad de los datos, vectorizar el cálculo diferencial discreto sobre series temporales, caracterizar distribuciones asimétricas y valores atípicos, desagregar espacialmente la ocupación del recinto y ajustar modelos matemáticos constitutivos.

En este contexto, el presente estudio extiende el sistema anterior hacia un *pipeline* científico automatizado y reproducible desde terminal en Linux, orientado a responder cuantitativamente las siguientes preguntas de investigación:

1. **Distribuciones y dispersión de velocidad:** ¿Qué diferencias estadísticas y morfológicas existen entre las distribuciones de velocidad de los nueve experimentos analizados, y cómo influye la unidad de análisis seleccionada (pasos instantáneos frente a medias individuales por peatón)?
2. **Ocupación espacial y cinemática local:** ¿Qué regiones del corredor concentran la mayor frecuencia de ocupación y densidad instantánea de peatones, y cómo se relacionan espacialmente dichas concentraciones con las velocidades observadas?
3. **Interacción local y modelado matemático:** ¿Qué relación funcional vincula el espaciamiento medio respecto de los $K = 10$ vecinos más cercanos ($\bar{s}_{10}$) con la velocidad de desplazamiento, qué modelo (lineal de referencia o exponencial de Weidmann) describe mejor dicha relación y cuál es el significado físico, incertidumbre y capacidad de generalización de sus parámetros fuera de la muestra de ajuste? *(Abordado en la Sección 4).*
4. **Relación fundamental colectiva:** ¿Cómo interactúan la densidad ($\rho$), la velocidad ($v$) y el flujo peatonal —tanto el flujo de cruce medido ($J = N/\Delta t$) como el flujo específico fundamental ($q = \rho v$)— bajo distintas configuraciones geométricas de entrada y salida?
5. **Limitaciones experimentales y metodológicas:** ¿Qué artefactos, sesgos y limitaciones presentan los registros ópticos PeTrack y los procedimientos numéricos empleados (criterio IQR, suavizado por media móvil y agregación macroscópica) para representar fielmente el movimiento peatonal?

---

## 2. Datos y metodología

### 2.1. Descripción de los experimentos y hallazgo crítico sobre frecuencia de muestreo

El conjunto de datos analizado proviene del archivo experimental *Pedestrian Dynamics Data Archive* del *Forschungszentrum Jülich* (2018), serie `uni_corr_500_01` a `uni_corr_500_09`. Los ensayos se ejecutaron en un corredor rectilíneo cerrado de $18.0\text{ m}$ de longitud total y $W = 5.0\text{ m}$ de ancho libre ($y \in [0.0, 5.0]\text{ m}$), definiendo una región central de medición (ROI) de $8.0\text{ m} \times 5.0\text{ m}$ ($x \in [-4.0, 4.0]\text{ m}$, área $A = 40.0\text{ m}^2$). Para controlar experimentalmente el régimen de densidad dentro del corredor, en cada corrida se regularon los anchos de las aberturas de entrada ($b_1$) y de salida ($b_2$), alternando el sentido longitudinal de circulación entre ensayos consecutivos para agilizar la logística experimental.

Cada archivo en texto plano inicia con metadatos de encabezado generados por el software de seguimiento óptico cenital **PeTrack** (`# framerate`, `# id frame x/m y/m z/m`), seguidos por registros tabulares con cinco variables: identificador del individuo (`id_peaton`), número de fotograma (`frame`) y coordenadas espaciales en metros (`x`, `y`, `z`, donde `z` representa la altura estimada de la cabeza del peatón).

Durante la refactorización de la etapa `CargaExperimentos`, el parseo automatizado de los encabezados mediante expresiones regulares reveló una **heterogeneidad crítica de muestreo** que había pasado inadvertida en el Laboratorio 1:

- Ocho de los nueve ensayos (`uni_corr_500_01` y `uni_corr_500_03` a `uni_corr_500_09`) fueron capturados a una frecuencia de **$16.0\text{ FPS}$** ($\Delta t = 0.0625\text{ s}$), tal como indica su encabezado `# framerate: 16 fps`.
- Únicamente el segundo ensayo (`uni_corr_500_02`) fue registrado a **$25.0\text{ FPS}$** ($\Delta t = 0.0400\text{ s}$, con delimitadores de tabulación y altura fija $z = 1.760\text{ m}$).

En el Laboratorio 1, al omitirse los encabezados `#` sin extraer `fps_archivo`, el sistema aplicó por defecto $25.0\text{ FPS}$ a la totalidad de los archivos, sobreestimando artificialmente las velocidades y flujos de ocho experimentos en un factor $25/16 = 1.5625$ (lo que explicaba la velocidad media anómala de $2.28\text{ m/s}$ en `Exp 01` y el quiebre no monótono entre `Exp 01`, `Exp 02` y `Exp 03`). Al respetar la frecuencia nativa de cada encabezado PeTrack (salvo que el usuario fuerce `--fps` por consola), la velocidad media de flujo libre en `Exp 01` se corrige a un valor biomecánicamente realista de $1.46\text{ m/s}$ y la curva velocidad–densidad recupera una monotonicidad estricta a lo largo de los nueve ensayos.

| Experimento | FPS header | Sentido de marcha | $b_1$ (m) | $b_2$ (m) | Reg. crudos | Excl. $z \le 0$ | Reg. válidos | Peatones | Obs. en ROI | Fuera de $y \in [0,5]$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uni_corr_500_01` | 16.0 | Der $\to$ Izq | 1.00 | 5.00 | 28,993 | 1 | 28,992 | 141 | 12,243 | 4 |
| `uni_corr_500_02` | 25.0 | Der $\to$ Izq | 2.00 | 5.00 | 165,585 | 0 | 165,585 | 760 | 130,911 | 0 |
| `uni_corr_500_03` | 16.0 | Izq $\to$ Der | 5.00 | 3.00 | 193,908 | 1 | 193,907 | 915 | 128,291 | 0 |
| `uni_corr_500_04` | 16.0 | Der $\to$ Izq | 4.00 | 5.00 | 264,102 | 1 | 264,101 | 908 | 175,252 | 54 |
| `uni_corr_500_05` | 16.0 | Izq $\to$ Der | 5.00 | 5.00 | 272,000 | 1 | 271,999 | 932 | 183,986 | 813 |
| `uni_corr_500_06` | 16.0 | Der $\to$ Izq | 4.00 | 5.00 | 331,471 | 1 | 331,470 | 951 | 214,037 | 1 |
| `uni_corr_500_07` | 16.0 | Izq $\to$ Der | 5.00 | 3.00 | 386,510 | 1 | 386,509 | 935 | 273,578 | 0 |
| `uni_corr_500_08` | 16.0 | Der $\to$ Izq | 2.00 | 5.00 | 433,875 | 1 | 433,874 | 917 | 315,295 | 0 |
| `uni_corr_500_09` | 16.0 | Izq $\to$ Der | 5.00 | 1.00 | 572,507 | 1 | 572,506 | 439 | 472,878 | 491 |
| **Total global** | — | — | — | — | **2,648,951** | **8** | **2,648,943** | **6,898** | **1,906,471** | **1,363** |

*Cuadro 1: Condiciones geométricas, frecuencia de muestreo nativa y auditoría de validación de datos (`reporte_validacion.csv`).*

### 2.2. Procedimientos de validación, limpieza y organización tabular con Pandas

La etapa `PreparacionTrayectorias` sustituye las listas anidadas por `DataFrames` tipados de **Pandas**, ejecutando una secuencia determinista de reglas de integridad y limpieza documentadas en `reporte_validacion.csv` (Cuadro 1):

1. **Integridad numérica y estructural:** Lectura vectorizada con `pd.read_csv(..., sep=r"\s+", comment="#")` y coerción segura a coma flotante (`errors="coerce"`), verificando mediante máscaras booleanas `np.isfinite` la ausencia total de valores `NaN`, `±Inf` o filas truncadas ($0$ casos en los $9$ archivos).
2. **Dominio de identificadores, fotogramas y calibración vertical ($z > 0$):** Se exige `id_peaton > 0` entero, `frame >= 0` entero y altura física $z > 0\text{ m}$. Esta regla detectó y excluyó exactamente **$8$ registros espurios** ($1$ en cada archivo de $16\text{ FPS}$): puntos estáticos de calibración de suelo de PeTrack registrados en `frame = 0` con altura `z = 0.0 m` cerca del centro del pasillo $(x \approx -0.8\text{ a }0.0\text{ m},\; y \approx 2.5\text{ m})$ y longitud unitaria ($N_{\text{obs}} = 1$). En los registros válidos restantes, $z$ oscila consistentemente entre $1.473\text{ m}$ y $1.986\text{ m}$.
3. **Ordenamiento temporal, deduplicación y prevención de división por cero:** Los registros se ordenan establemente por `(id_peaton, frame)` mediante *mergesort*, eliminando posibles duplicados de fotograma por individuo (`drop_duplicates(subset=["id_peaton", "frame"])`) y descartando trayectorias con menos de $2$ observaciones. Tras la limpieza, se verificó que el $100\%$ de las transiciones intra-peatón cumplen $\Delta\text{frame} = \text{frame}_{i+1} - \text{frame}_i = 1$ ($0$ fotogramas duplicados, $0$ saltos de fotogramas faltantes y $0$ intervalos $\Delta t_i \le 0$). Adicionalmente, todas las divisiones vectorizadas incorporan máscaras explícitas `np.where(paso_valido & (dt > 0), ...)` para impedir cualquier división por cero incluso ante futuros datasets con ruido o discontinuidades.
4. **Condiciones geométricas de borde:** En lugar de truncar trayectorias que exceden momentáneamente las paredes laterales $y \in [0.0, 5.0]\text{ m}$ ($1{,}363$ observaciones totales: proyección óptica de cabezas inclinadas hasta $y = -0.41\text{ m}$ o $5.10\text{ m}$ en `Exp 04`–`05`, y evacuación lateral real por salidas de emergencia hasta $y = -2.55\text{ m}$ en `Exp 09`), se conservan en la reconstrucción cinemática individual para no introducir cortes artificiales, añadiendo la columna booleana `en_corredor_central` ($x \in [-4, 4] \land y \in [0, 5]$) para restringir estrictamente los cálculos de densidad y mapas de calor al recinto físico de $40.0\text{ m}^2$.

### 2.3. Operaciones vectorizadas con NumPy y construcción de variables cinemáticas

Sea el `DataFrame` validado de un experimento ordenado contiguamente por `(id_peaton, frame)` con $N$ filas. En la etapa `AnalisisIndividual`, las diferencias consecutivas entre las posiciones $p_i = (x_i, y_i)$ y $p_{i+1} = (x_{i+1}, y_{i+1})$ se calculan de forma 100% vectorizada sobre arreglos contiguos `float64` de **NumPy**, restringiendo la validez del paso a observaciones del mismo individuo mediante la máscara booleana $M_i \equiv (\text{id}_{i+1} = \text{id}_i) \land (\Delta t_i > 0)$:

$$d_i = \sqrt{(x_{i+1} - x_i)^2 + (y_{i+1} - y_i)^2}, \qquad \Delta t_i = \frac{\text{frame}_{i+1} - \text{frame}_i}{\text{FPS}}, \qquad v_i = \frac{d_i}{\Delta t_i}$$

Cuando $M_i$ es falsa (última observación de cada peatón), se asigna `NaN`, garantizando que jamás se calculen desplazamientos espurios entre el final de un peatón y el inicio del siguiente.

Dado que $v_i$ representa una rapidez media sobre el intervalo $[t_i, t_{i+1}]$, su instante temporal representativo corresponde al punto medio $t^{(v)}_i = \frac{1}{2}(t_i + t_{i+1})$. De este modo, la tasa de variación temporal de la rapidez (aproximación discreta de la aceleración tangencial, que captura cambios en la magnitud de la velocidad pero no la aceleración centrípeta por curvatura) se evalúa respetando intervalos potencialmente desiguales mediante:

$$a^{(t)}_i = \frac{v_{i+1} - v_i}{t^{(v)}_{i+1} - t^{(v)}_i} = \frac{v_{i+1} - v_i}{\frac{1}{2}(\Delta t_i + \Delta t_{i+1})}$$

sobre pasos consecutivos válidos del mismo individuo ($\text{id}_{i+2} = \text{id}_i$). Finalmente, las métricas agregadas por peatón —distancia total recorrida $D_r = \sum d_i$, rapidez máxima $v_{\max} = \max_i v_i$, desplazamiento neto $D = \|p_{\text{fin}} - p_{\text{ini}}\|_2$, velocidad media $\bar{v}_p = D_r / T_{\text{total}}$ y eficiencia espacial $E = D / D_r$— se obtienen sin bucles sobre observaciones mediante reducciones por segmentos `np.add.reduceat` y `np.maximum.reduceat`.

### 2.4. Comparación de rendimiento y consistencia numérica (Lab 1 vs. NumPy)

Para cuantificar el impacto computacional de la vectorización (Sección 5.3), se comparó el cálculo simultáneo de distancia acumulada, velocidad media y velocidad máxima por trayectoria empleando: (a) el algoritmo iterativo original del Laboratorio 1 (bucles `for` en Python puro y `math.sqrt`), y (b) el kernel vectorizado con `np.hypot`, diferencias de arreglos y `reduceat`. Se ejecutaron $5$ mediciones repetidas por experimento (más calentamiento previo) y $3$ repeticiones sobre el conjunto global consolidado usando `time.perf_counter()`.

| Experimento | $N$ obs. | Peatones | Mediana Lab 1 (ms) | DE Lab 1 (ms) | Mediana NumPy (ms) | DE NumPy (ms) | *Speedup* ($\times$) | Máx. $\|\Delta\|$ numérico |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uni_corr_500_01` | 28,992 | 141 | 51.48 | 0.67 | 0.34 | 0.03 | **150.9$\times$** | $2.13 \times 10^{-14}$ |
| `uni_corr_500_02` | 165,585 | 760 | 292.25 | 1.21 | 4.39 | 0.13 | **66.6$\times$** | $1.60 \times 10^{-14}$ |
| `uni_corr_500_03` | 193,907 | 915 | 344.03 | 1.70 | 5.04 | 0.09 | **68.2$\times$** | $2.13 \times 10^{-14}$ |
| `uni_corr_500_04` | 264,101 | 908 | 468.63 | 2.90 | 7.03 | 0.36 | **66.7$\times$** | $2.49 \times 10^{-14}$ |
| `uni_corr_500_05` | 271,999 | 932 | 487.29 | 2.12 | 7.24 | 2.68 | **67.3$\times$** | $5.68 \times 10^{-14}$ |
| `uni_corr_500_06` | 331,470 | 951 | 587.23 | 3.34 | 8.75 | 0.39 | **67.1$\times$** | $2.31 \times 10^{-14}$ |
| `uni_corr_500_07` | 386,509 | 935 | 688.61 | 2.39 | 10.30 | 0.13 | **66.9$\times$** | $2.66 \times 10^{-14}$ |
| `uni_corr_500_08` | 433,874 | 917 | 777.19 | 2.05 | 11.81 | 0.37 | **65.8$\times$** | $3.91 \times 10^{-14}$ |
| `uni_corr_500_09` | 572,506 | 439 | 1027.16 | 5.85 | 16.53 | 2.59 | **62.1$\times$** | $1.99 \times 10^{-13}$ |
| **Total Global** | **2,648,943** | **6,898** | **4702.24** | **0.56** | **73.89** | **0.19** | **63.6$\times$** | **$1.99 \times 10^{-13}$** |

*Cuadro 2: Benchmark comparativo entre la implementación iterativa (Lab 1) y vectorizada (NumPy, Lab 2) (`benchmark_vectorizacion.csv`).*

Los resultados del Cuadro 2 demuestran tres propiedades fundamentales:
1. **Equivalencia numérica exacta:** La discrepancia absoluta máxima entre ambas implementaciones sobre los $2.65\text{ millones}$ de registros es de $1.99 \times 10^{-13}\text{ m}$ (y $\text{m/s}$), atribuible exclusivamente a diferencias de redondeo en el último bit (*ULP*) de coma flotante IEEE 754 entre `math.sqrt(dx*dx + dy*dy)` y la rutina estabilizada `np.hypot` en C.
2. **Escalamiento lineal y aceleración de dos órdenes de magnitud:** El tiempo global cae desde $4.70\text{ s}$ hasta **$73.9\text{ ms}$** (*speedup* global de **$63.6\times$**). En `Exp 01` ($N = 28{,}992$, que cabe íntegramente en caché L2/L3 del procesador), la aceleración alcanza **$150.9\times$**; para $N \ge 1.6 \times 10^5$, el ancho de banda de memoria principal estabiliza el *speedup* en torno a $62\times\text{--}68\times$, manteniendo en ambos casos complejidad $O(N)$ con una constante multiplicativa $64$ veces menor por eliminación del despacho dinámico de *bytecode* e indirección de punteros a objetos `Observacion`.
3. **Ventajas y limitaciones de la vectorización:** Si bien NumPy ofrece una ganancia drástica en rendimiento y expresividad matemática, exige alojar arreglos intermedios contiguos en RAM (varios vectores `float64` de longitud $N$, lo que limitaría datasets que excedan la memoria física sin particionamiento por bloques) y resulta menos directo para algoritmos intrínsecamente secuenciales con estado condicional complejo.

### 2.5. Arquitectura orientada a objetos y ejecución reproducible

El sistema conserva el patrón arquitectónico *Pipeline* del Laboratorio 1 (`Pipeline`, `EtapaPipeline`, `ContextoPipeline` inmutable), distribuyendo las nuevas responsabilidades en ocho módulos desacoplados dentro de `stages/`: `CargaExperimentos`, `PreparacionTrayectorias`, `AnalisisIndividual`, `AnalisisEstadistico`, `AnalisisEspacial`, `ComparacionExperimentos`, `GeneracionVisualizaciones` y `ExportacionResultados` (dejando un punto limpio de extensión en `ResultadoAnalisis` para acoplar la etapa de ajuste con `SciPy`). La ejecución completa se invoca sin intervención manual desde consola en Linux mediante `python3 main.py --input ./data --output ./results`, almacenando automáticamente `configuracion_ejecucion.json` con todos los hiperparámetros y versiones de bibliotecas empleadas.

---

## 3. Análisis estadístico y visualización

### 3.1. Estadística descriptiva y justificación de la unidad de análisis

Para caracterizar rigurosamente la rapidez de desplazamiento, la etapa `AnalisisEstadistico` calcula los indicadores descriptivos exigidos en **dos unidades de análisis complementarias**:
1. **Rapidez instantánea por paso ($v_i$):** Cada intervalo elemental $\Delta t_i$ constituye una observación ($n = 2{,}642{,}045$ pasos válidos globales). Estadísticamente, equivale a una **ponderación por tiempo de exposición**: los peatones que permanecen más tiempo dentro del corredor aportan proporcionalmente más muestras.
2. **Velocidad media por peatón ($\bar{v}_p = D_r / T_{\text{total}}$):** Cada individuo representa una observación ($n = 6{,}898$ peatones), otorgando **igual peso estadístico a cada persona** con independencia de su tiempo de tránsito.

| Experimento | Unidad | $n$ | Media | Mediana | Mín | Máx | Varianza | DE | $Q_1$ | $Q_3$ | IQR | $P_{10}$ | $P_{90}$ | % IQR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 01` | Inst. | 28,851 | 1.447 | 1.218 | 0.000 | 79.33 | 1.807 | 1.344 | 1.031 | 1.633 | 0.603 | 0.815 | 2.385 | 6.68% |
| `Exp 01` | Peatón | 141 | 1.462 | 1.461 | 0.003 | 2.255 | 0.054 | 0.232 | 1.344 | 1.558 | 0.214 | 1.232 | 1.686 | 4.26% |
| `Exp 02` | Inst. | 164,825 | 1.175 | 1.164 | 0.000 | 4.196 | 0.062 | 0.249 | 1.029 | 1.312 | 0.283 | 0.898 | 1.465 | 3.15% |
| `Exp 02` | Peatón | 760 | 1.192 | 1.188 | 0.650 | 1.867 | 0.020 | 0.141 | 1.101 | 1.273 | 0.171 | 1.029 | 1.365 | 2.50% |
| `Exp 03` | Inst. | 192,992 | 0.922 | 0.790 | 0.000 | 8.758 | 0.172 | 0.415 | 0.647 | 1.129 | 0.482 | 0.552 | 1.540 | 3.03% |
| `Exp 03` | Peatón | 915 | 0.945 | 0.916 | 0.667 | 2.105 | 0.028 | 0.169 | 0.820 | 1.028 | 0.208 | 0.780 | 1.113 | 3.83% |
| `Exp 04` | Inst. | 263,193 | 0.690 | 0.584 | 0.000 | 18.41 | 0.122 | 0.349 | 0.455 | 0.842 | 0.387 | 0.373 | 1.139 | 4.21% |
| `Exp 04` | Peatón | 908 | 0.747 | 0.664 | 0.443 | 1.540 | 0.052 | 0.227 | 0.576 | 0.848 | 0.271 | 0.537 | 1.086 | 5.40% |
| `Exp 05` | Inst. | 271,067 | 0.667 | 0.550 | 0.000 | 134.96 | 0.458 | 0.677 | 0.446 | 0.819 | 0.373 | 0.377 | 1.078 | 3.65% |
| `Exp 05` | Peatón | 932 | 0.722 | 0.622 | 0.013 | 4.576 | 0.084 | 0.290 | 0.566 | 0.770 | 0.204 | 0.540 | 1.075 | 10.30% |
| `Exp 06` | Inst. | 330,519 | 0.599 | 0.498 | 0.000 | 15.32 | 0.108 | 0.328 | 0.380 | 0.738 | 0.357 | 0.308 | 1.011 | 4.15% |
| `Exp 06` | Peatón | 951 | 0.646 | 0.549 | 0.338 | 1.590 | 0.055 | 0.235 | 0.496 | 0.696 | 0.200 | 0.467 | 0.991 | 9.78% |
| `Exp 07` | Inst. | 385,574 | 0.495 | 0.405 | 0.000 | 14.72 | 0.086 | 0.294 | 0.301 | 0.611 | 0.311 | 0.240 | 0.854 | 4.73% |
| `Exp 07` | Peatón | 935 | 0.544 | 0.461 | 0.282 | 1.586 | 0.046 | 0.215 | 0.428 | 0.534 | 0.105 | 0.407 | 0.868 | 15.19% |
| `Exp 08` | Inst. | 432,957 | 0.438 | 0.387 | 0.000 | 28.72 | 0.104 | 0.323 | 0.225 | 0.564 | 0.339 | 0.072 | 0.853 | 4.47% |
| `Exp 08` | Peatón | 917 | 0.519 | 0.531 | 0.205 | 1.442 | 0.043 | 0.206 | 0.369 | 0.599 | 0.230 | 0.267 | 0.688 | 4.36% |
| `Exp 09` | Inst. | 572,067 | 0.191 | 0.116 | 0.000 | 6.132 | 0.063 | 0.251 | 0.048 | 0.238 | 0.190 | 0.023 | 0.421 | 6.87% |
| `Exp 09` | Peatón | 439 | 0.330 | 0.196 | 0.014 | 2.556 | 0.134 | 0.366 | 0.143 | 0.350 | 0.207 | 0.112 | 0.671 | 10.25% |

*Cuadro 3: Indicadores estadísticos descriptivos de velocidad ($\text{m/s}$, varianza en $\text{m}^2/\text{s}^2$) por experimento y unidad de análisis (`estadisticos_velocidad.csv`).*

La comparación entre ambas unidades en el Cuadro 3 y el Panel B de la **Visualización 2** demuestra por qué la elección de la unidad de análisis no es neutral:
- En **flujo libre (`Exp 01` y `Exp 02`)**, todos los peatones atraviesan el pasillo en tiempos similares ($\sim 8.7\text{--}12.8\text{ s}$), por lo que la media instantánea ($1.447\text{ m/s}$ en `Exp 01`) y la media por peatón ($1.462\text{ m/s}$) difieren en apenas $1.0\%$. Sin embargo, la desviación estándar instantánea ($1.344\text{ m/s}$ en `Exp 01`) es casi seis veces mayor que la inter-peatonal ($0.232\text{ m/s}$), ya que la serie instantánea captura la oscilación paso a paso de la cabeza y artefactos ópticos periféricos que se promedian al integrar sobre toda la trayectoria.
- En **congestión severa (`Exp 09`)**, la media instantánea cae a **$0.191\text{ m/s}$** (mediana $0.116\text{ m/s}$), un **$42.1\%$ por debajo** de la media por peatón ($0.330\text{ m/s}$, mediana $0.196\text{ m/s}$). Esto ocurre por un **sesgo de permanencia física**: los individuos atrapados en el centro del cuello de botella tardan más de $120\text{ s}$ en salir (aportando cerca de $2{,}000$ fotogramas lentos cada uno), mientras que los primeros peatones que cruzaron antes de formarse el tapón tardaron menos de $15\text{ s}$ (aportando diez veces menos fotogramas). En consecuencia, la unidad *instantánea* es la apropiada para caracterizar el estado físico local del campo de tráfico y ajustar modelos locales $v(\bar{s}_{10})$, mientras que la unidad *por peatón* es indispensable para evaluar la experiencia individual de tránsito.

### 3.2. Distribuciones de velocidad, dispersión y análisis físico de valores atípicos (IQR)

Las **Visualizaciones 1, 2 y 3** evidencian una transformación estructural profunda en las distribuciones de rapidez a medida que aumenta la restricción del flujo:

![Visualización 1](../results/graficos/01_trayectorias_espaciales.png)

![Visualización 2](../results/graficos/02_histograma_velocidades.png)

![Visualización 3](../results/graficos/03_boxplot_velocidades_experimento.png)

1. **Morfología de las distribuciones:** En baja densidad (`Exp 01` y `Exp 02`), la distribución por peatón es unimodal, estrecha ($\text{IQR} = 0.17\text{--}0.21\text{ m/s}$) y cuasi-simétrica (media $\approx$ mediana en $1.46\text{ m/s}$ y $1.19\text{ m/s}$), asociada a trayectorias rectilíneas de altísima eficiencia espacial ($\bar{E} = 0.980\text{--}0.984$). A partir de `Exp 03` ($\rho = 1.26\text{ p/m}^2$) y hasta `Exp 08` ($\rho = 2.30\text{ p/m}^2$), la distribución se desplaza sistemáticamente hacia velocidades menores y desarrolla **asimetría positiva** (media $>$ mediana, reflejada por los diamantes naranjas sobre la línea central en la Visualización 3A). Finalmente, en `Exp 09` ($\rho = 2.50\text{ p/m}^2$, $b_2 = 1.0\text{ m}$), la distribución colapsa contra el origen ($Q_1 = 0.048\text{ m/s}$, $P_{10} = 0.023\text{ m/s}$), donde los peatones pasan en promedio el **$62.9\%$ de su tiempo detenidos** ($v_i < 0.2\text{ m/s}$) describiendo trayectorias zigzagueantes y envolventes ($\bar{E} = 0.565$, Visualización 1).
2. **Identificación y clasificación física de valores atípicos (IQR):** Aplicando el criterio $v_i < Q_1 - 1.5\,\text{IQR}$ o $v_i > Q_3 + 1.5\,\text{IQR}$, entre el $3.03\%$ (`Exp 03`) y el $6.87\%$ (`Exp 09`) de los pasos instantáneos son señalados inicialmente como atípicos ($124{,}568$ pasos en total). Lejos de eliminarlos automáticamente, su clasificación física (`analisis_atipicos_iqr.csv`, Cuadro 4) demuestra que el criterio estadístico IQR captura mayoritariamente dinámicas reales en distribuciones asimétricas:
   - **Comportamientos peatonales legítimos ($96.6\%$ de los atípicos totales):** En `Exp 02` (flujo uniforme con $\text{IQR} = 0.283\text{ m/s}$), el límite inferior es positivo ($0.605\text{ m/s}$), marcando como atípicos inferiores $1{,}911$ episodios legítimos de frenado momentáneo. A la inversa, en `Exp 09` la masa estancada comprime el límite superior IQR a apenas **$0.522\text{ m/s}$**; por ello, **$38{,}880$ de sus $39{,}323$ atípicos ($98.9\%$)** corresponden simplemente a peatones caminando a velocidad normal ($0.52 < v_i \le 2.50\text{ m/s}$) tras cruzar el portal de salida en $x = +4.0\text{ m}$ (trazos verdes/amarillos a la derecha del estrechamiento en la Visualización 1, `Exp 09`) o al inicio del ensayo antes del bloqueo. Eliminarlos sesgaría gravemente el régimen libre de los modelos espaciamiento–velocidad.
   - **Movimientos excepcionales ($2.5 < v_i \le 5.0\text{ m/s}$, $4{,}187$ pasos, $3.36\%$ de los atípicos):** Asociados a zancadas rápidas de adelantamiento o amplificación del balanceo longitudinal de la cabeza en visión cenital.
   - **Errores reales de medición óptica ($v_i > 5.0\text{ m/s}$, solo $213$ pasos en todo el repositorio, $0.008\%$ del dataset):** Saltos físicamente imposibles del rastreador PeTrack concentrados en dos situaciones identificables: distorsión de perspectiva en el borde extremo fuera de cámara ($x < -10\text{ m}$ en `Exp 01`, con $107$ pasos de hasta $79.33\text{ m/s}$) y pérdida/reasignación puntual de marcador en el borde lateral (`id_peaton = 114` en `Exp 05`, fotogramas $2581\text{--}2639$, con $72$ saltos de hasta $134.96\text{ m/s}$).

| Experimento | Lím. inf. (m/s) | Lím. sup. (m/s) | Total atípicos (%) | Legítimos bajos | Legítimos altos ($\le 2.5$) | Excepcionales ($2.5\text{--}5.0$) | Error óptico ($> 5.0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 01` | 0.127 | 2.537 | 1,928 (6.68%) | 65 | 0 | 1,756 | 107 |
| `Exp 02` | 0.605 | 1.736 | 5,195 (3.15%) | 1,911 | 3,072 | 212 | 0 |
| `Exp 03` | -0.076 | 1.852 | 5,839 (3.03%) | 0 | 5,024 | 811 | 4 |
| `Exp 04` | -0.125 | 1.422 | 11,091 (4.21%) | 0 | 10,869 | 216 | 6 |
| `Exp 05` | -0.113 | 1.378 | 9,905 (3.65%) | 0 | 9,607 | 226 | 72 |
| `Exp 06` | -0.156 | 1.273 | 13,716 (4.15%) | 0 | 13,408 | 302 | 6 |
| `Exp 07` | -0.165 | 1.078 | 18,222 (4.73%) | 0 | 18,116 | 101 | 5 |
| `Exp 08` | -0.284 | 1.072 | 19,349 (4.47%) | 0 | 19,216 | 125 | 8 |
| `Exp 09` | -0.237 | 0.522 | 39,323 (6.87%) | 0 | 38,880 | 438 | 5 |

*Cuadro 4: Clasificación física de observaciones identificadas mediante el criterio $1.5\,\text{IQR}$ (`analisis_atipicos_iqr.csv`).*

### 3.3. Análisis temporal y suavizado mediante media móvil

La evolución temporal de la rapidez se suavizó aplicando la media móvil causal $\bar{v}_i = \frac{1}{k}\sum_{j=0}^{k-1} v_{i-j}$ mediante vistas vectorizadas `sliding_window_view` de NumPy con máscara estricta de frontera `id[i] == id[i-k+1]`, garantizando que jamás se mezclen observaciones de peatones o experimentos distintos (**Visualización 4**).

![Visualización 4](../results/graficos/04_serie_temporal_velocidad_suavizado.png)

El contraste entre la señal cruda y las ventanas $k \in \{5, 9, 25\}$ revela dos fenómenos biomecánicos y colectivos bien diferenciados:
- **Filtrado de la oscilación bípeda de marcha:** En régimen fluido (`Exp 01`, Peatón ID=2, Panel superior izquierdo), la rapidez instantánea cruda oscila periódicamente entre $0.8\text{ m/s}$ y $2.2\text{ m/s}$ con frecuencia $\sim 2\text{ Hz}$ debido al balanceo de aceleración/desaceleración de la cabeza en cada apoyo plantar. Una ventana de **$k = 9\text{ frames}$** ($0.5625\text{ s}$ a $16\text{ FPS}$, equivalente a un ciclo de paso humano) atenúa la desviación estándar intra-trayectoria en un **$77.4\%$** en `Exp 01` (de $1.000\text{ m/s}$ a $0.226\text{ m/s}$) y entre **$67.7\%$ y $69.6\%$** en `Exp 03`–`05`, preservando la tendencia cinemática real.
- **Ondas colectivas *stop-and-go* en congestión:** En `Exp 09` (Peatón ID=20, Panel superior derecho), $k = 9$ reduce la desviación estándar intra-trayectoria en solo un **$24.7\%$** (de $0.255$ a $0.192\text{ m/s}$), puesto que la variabilidad no proviene de ruido de alta frecuencia sino de **ondas macroscópicas de parada y avance** con período de $8\text{--}12\text{ s}$ durante $130\text{ s}$, seguidas por una aceleración abrupta hasta $1.4\text{ m/s}$ al franquear la salida. A escala colectiva (Panel inferior), la rapidez media en el ROI confirma un estado estacionario en `Exp 01` ($\sim 1.5\text{ m/s}$), una relajación gradual hacia equilibrio congestionado en `Exp 03` y `Exp 05`, y un colapso progresivo hasta $< 0.10\text{ m/s}$ en `Exp 09` (observándose además a $t \approx 160\text{ s}$ en `Exp 05` cómo el artefacto óptico puntual del `id=114` perturba la media instantánea cuando quedan pocos individuos en el ROI).
- **Efecto del tamaño de ventana $k$ y limitaciones del procedimiento:** Con $k = 5$ ($0.31\text{ s}$) persiste rizado residual del paso bípedo; $k = 9$ ($0.56\text{ s}$) equilibra supresión de ruido y fidelidad dinámica; mientras que $k = 25$ ($1.56\text{ s}$) sobre-suaviza la señal, achatando picos legítimos de frenado y aceleración. Metodológicamente, la media móvil causal presenta cuatro limitaciones intrínsecas: (i) introduce un **retardo de fase** de $(k-1)/(2\,\text{FPS})$ segundos ($0.25\text{ s}$ para $k=9$, $0.75\text{ s}$ para $k=25$), desplazando los cambios de velocidad hacia la derecha en el tiempo; (ii) genera **pérdida de borde inicial** (`NaN` en las primeras $k-1$ muestras de cada trayectoria); (iii) pondera uniformemente valores dentro de la ventana, por lo que un único *outlier* óptico contamina $k$ puntos consecutivos en forma de pulso rectangular; y (iv) asume muestreo temporal equiespaciado.

### 3.4. Patrones espaciales de ocupación y mapas de calor

Mediante agregación bidimensional en NumPy (`np.histogram2d`) sobre una malla regular de $32 \times 20$ celdas cuadradas de $0.25\text{ m} \times 0.25\text{ m}$ ($A_{\text{celda}} = 0.0625\text{ m}^2$) en el área central $[-4, 4] \times [0, 5]\text{ m}$, la **Visualización 5** distingue explícitamente dos magnitudes físicas:
1. **Frecuencia acumulada de observaciones ($C_{a,b}$, columna izquierda):** Conteo bruto de registros por celda a lo largo de todo el experimento. Esta magnitud depende tanto de la concentración peatonal como de la duración total de grabación y la tasa de muestreo FPS (p. ej., un ensayo largo o a $25\text{ FPS}$ acumula más conteos que uno breve a $16\text{ FPS}$ a igual densidad real).
2. **Densidad instantánea media por celda ($\bar{\rho}_{a,b} = \frac{C_{a,b}}{N_{\text{frames}} \cdot A_{\text{celda}}}$ en $\text{peatones/m}^2$, columna derecha):** Normaliza el conteo por el área elemental y la cantidad de fotogramas activos, representando el número esperado de personas por metro cuadrado en un instante dado y permitiendo comparar directamente todos los ensayos bajo una escala física común.

![Visualización 5](../results/graficos/05_mapa_calor_espacial.png)

El análisis conjunto de la Visualización 5 y del campo espacial de velocidades por celda revela tres patrones geométrico-cinemáticos clave:
- **Canalización inducida por condiciones de entrada (`Exp 01`):** Con densidad global baja ($\bar{\rho} = 0.25\text{ p/m}^2$, $\rho_{\max,\text{celda}} = 0.85\text{ p/m}^2$), la ocupación no es uniforme sino bimodal en el eje transversal, formando **dos carriles preferentes** en torno a $y \approx 1.5\text{ m}$ e $y \approx 3.6\text{ m}$ inducidos por la guía divisora dispuesta en la entrada ($b_1 = 1.0\text{ m}$). Al no existir interferencia mutua, la correlación espacial ocupación–velocidad es nula ($r_{\text{esp}} = -0.085$) y la rapidez se mantiene uniforme ($\sim 1.47\text{--}1.49\text{ m/s}$ en las cuatro subzonas).
- **Ocupación transversal plena con distancia de timidez a muros (`Exp 03` y `Exp 05`):** Con entrada abierta de $5.0\text{ m}$, los peatones utilizan toda la sección central $y \in [0.3, 4.7]\text{ m}$, dejando franjas vacías de $\sim 0.25\text{ m}$ junto a las paredes laterales ($y \approx 0$ e $y \approx 5\text{ m}$) por el efecto de *distancia de timidez* (*wall shyness*). En `Exp 03` ($b_2 = 3.0\text{ m}$), la densidad local sube suavemente hacia la salida derecha (hasta $2.11\text{ p/m}^2$), generando una correlación espacial negativa moderada con la velocidad ($r_{\text{esp}} = -0.430$).
- **Formación de arco de atascamiento frente al cuello de botella (`Exp 09`):** La restricción extrema de salida en $x = +4.0\text{ m}$ ($b_2 = 1.0\text{ m}$) transforma radicalmente la geometría de ocupación en un **embudo o semielipse de congestión** centrado en el eje de la puerta ($y \approx 2.5\text{ m}$), dejando esquinas muertas sin ocupación en $(x \to 4,\; y \to 0)$ y $(x \to 4,\; y \to 5)$. Mientras que la frecuencia acumulada supera las $2{,}200\text{ observaciones}$ por celda, la densidad instantánea media local alcanza picos críticos de **$7.80\text{ peatones/m}^2$** (equivalente a apenas $0.13\text{ m}^2/\text{persona}$, límite físico de contacto corporal), presentando una fuerte correlación espacial inversa con la velocidad ($r_{\text{esp}} = -0.645$): las celdas centrales de mayor ocupación exhiben velocidades medias inferiores a $0.15\text{ m/s}$ y tiempos medios de permanencia superiores a $23.1\text{ s}$ por subzona (`resultados_zonas.csv`).

---

## 4. Modelado matemático

### 4.1. Cálculo de vecinos más cercanos ($K = 10$) y condiciones de borde

Para vincular la cinemática individual con la disponibilidad local de espacio alrededor de cada peatón $i$ en el fotograma $t$, la etapa `ModeladoMatematico` (`stages/modelado.py`) evalúa el espaciamiento medio respecto de sus $K = 10$ vecinos más próximos:

$$\bar{s}_{10,i}(t) = \frac{1}{K} \sum_{k=1}^{K} d_{i,(k)}(t), \qquad d_{i,(k)}(t) = \sqrt{\bigl(x_i(t) - x_{(k)}(t)\bigr)^2 + \bigl(y_i(t) - y_{(k)}(t)\bigr)^2}$$

donde $d_{i,(1)}(t) \le d_{i,(2)}(t) \le \dots \le d_{i,(K)}(t)$ son las distancias euclidianas bidimensionales ordenadas hacia los $K$ peatones distintos más cercanos presentes simultáneamente en el mismo instante $t$.

La búsqueda espacial se implementó fotograma a fotograma mediante árboles k-dimensionales (`scipy.spatial.cKDTree`), garantizando complejidad promedio $\mathcal{O}(N \log N)$ y emparejamiento exacto entre $\bar{s}_{10,i}(t)$ y la rapidez instantánea $v_i(t)$ sobre los $N = 1{,}906{,}184$ pasos válidos dentro de la región central de medición. El tratamiento de bordes respeta estrictamente la geometría física del recinto:

- **Paredes laterales cerradas ($y \in [0.0, 5.0]\text{ m}$):** Los muros en $y = 0\text{ m}$ e $y = 5\text{ m}$ constituyen barreras físicas reales, por lo que no se emplean condiciones de contorno periódicas.
- **Prevención de truncamiento longitudinal en $x = \pm 4.0\text{ m}$:** Si bien las observaciones objetivo se restringen al ROI central ($x \in [-4.0, 4.0]\text{ m}$), el árbol `cKDTree` de cada fotograma indexa a la totalidad de peatones presentes dentro del corredor ($y \in [0.0, 5.0]\text{ m}$). Así, los individuos cercanos a las fronteras abiertas $x = \pm 4.0\text{ m}$ conservan sus vecinos reales situados inmediatamente aguas arriba o aguas abajo de la ventana central, evitando sesgos artificiales por truncamiento de borde. En los escasos fotogramas de baja ocupación con menos de $10$ vecinos disponibles, se promedia sobre los vecinos presentes exigiendo un mínimo de $K_{\min} = 3$.

### 4.2. Formulación y estimación de los modelos Lineal y de Weidmann

Sobre los pares empíricos $(\bar{s}_{10}, v)$ se ajustaron mediante mínimos cuadrados no lineales (`scipy.optimize.curve_fit`) dos modelos constitutivos:

1. **Modelo lineal de referencia:**
   $$v_{\text{lin}}(\bar{s}_{10}) = a + b\,\bar{s}_{10}$$
   donde $a$ representa el intercepto cinemático y $b$ la pendiente lineal de respuesta al espaciamiento.
2. **Modelo fundamental exponencial de Weidmann (1993):**
   $$v_{\text{Weidmann}}(\bar{s}_{10}) = v_0 \left[ 1 - \exp\!\left( \frac{l - \bar{s}_{10}}{v_0 T} \right) \right]$$
   cuyos tres parámetros poseen significado físico directo: $v_0$ es la rapidez deseada en flujo libre ($\bar{s}_{10} \to \infty$), $T$ es el tiempo característico de adaptación o brecha temporal segura, y $l$ corresponde al espaciamiento efectivo mínimo de detención ($v = 0$ cuando $\bar{s}_{10} = l$). La optimización se inicializó en $\boldsymbol{\theta}_0 = [v_{0,\text{p95}},\, 0.5\text{ s},\, l_{\text{p02}}]$ con cotas físicas $v_0 \in [0.20, 3.50]\text{ m/s}$, $T \in [0.05, 5.00]\text{ s}$ y $l \in [0.05, 2.00]\text{ m}$.

A partir de la matriz de covarianza asintótica $\boldsymbol{\Sigma} = \text{Cov}(\hat{\boldsymbol{\theta}})$ entregada por `curve_fit`, el error estándar e intervalo de confianza al $95\%$ de cada parámetro $\hat{\theta}_j$ se calculan mediante $\text{SE}(\hat{\theta}_j) = \sqrt{\Sigma_{jj}}$ e $\text{IC}_{95\%}(\hat{\theta}_j) = \hat{\theta}_j \pm 1.96\,\text{SE}(\hat{\theta}_j)$.

| Modelo | Parámetro | Unidad | Estimación | Error estándar ($\text{SE}$) | $\text{IC}_{95\%}$ | Interpretación física |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Lineal | $a$ | $\text{m/s}$ | $-0.248432$ | $0.000832$ | $[-0.250063,\; -0.246802]$ | Intercepto cinemático no físico ($v < 0$ si $\bar{s}_{10} < 0.31\text{ m}$) |
| Lineal | $b$ | $\text{s}^{-1}$ | $0.803099$ | $0.000823$ | $[0.801487,\; 0.804712]$ | Tasa de incremento lineal sin saturación |
| Weidmann | $v_0$ | $\text{m/s}$ | $1.683296$ | $0.004134$ | $[1.675194,\; 1.691399]$ | Velocidad deseada asintótica en flujo libre |
| Weidmann | $T$ | $\text{s}$ | $0.614902$ | $0.001209$ | $[0.612531,\; 0.617272]$ | Tiempo característico de reacción / brecha temporal |
| Weidmann | $l$ | $\text{m}$ | $0.539273$ | $0.000522$ | $[0.538250,\; 0.540296]$ | Espaciamiento efectivo mínimo de detención ($v = 0$) |

*Cuadro 5: Parámetros estimados, errores estándar e intervalos de confianza al $95\%$ sobre el conjunto global consolidado ($N = 1{,}906{,}184$ observaciones, `modelos_parametros.csv`).*

![Visualización 6](../results/graficos/06_espaciamiento_vs_velocidad.png)

Los parámetros estimados en el Cuadro 5 presentan incertidumbre relativa inferior al $0.25\%$ y plena coherencia biomecánica: una velocidad deseada en flujo libre de $v_0 = 1.683\text{ m/s}$, un tiempo de adaptación de $T = 0.615\text{ s}$ y un espaciamiento mínimo de bloqueo de $l = 0.539\text{ m}$ (compatible con la proyección corporal de un peatón detenido). Como muestra la **Visualización 6 (A)**, la curva de Weidmann sigue fielmente la concavidad de las medias empíricas agrupadas en todo el dominio: reproduce tanto el régimen de bloqueo severo ($\bar{s}_{10} \approx 0.54\text{ m}$) como la saturación asintótica hacia $v_0$ para $\bar{s}_{10} > 2.0\text{ m}$. En contraste, el modelo lineal carece de cota superior y diverge monótonamente en régimen fluido, además de predecir velocidades negativas no físicas para $\bar{s}_{10} < 0.31\text{ m}$.

### 4.3. Diagnóstico de residuos, dispersión e identificabilidad

La bondad de ajuste se cuantificó mediante el error cuadrático medio ($\text{MSE} = \frac{1}{N}\sum_{i=1}^N e_i^2$), la raíz del error cuadrático medio ($\text{RMSE} = \sqrt{\text{MSE}}$) y el coeficiente de determinación ($R^2 = 1 - \sum e_i^2 / \sum (v_i - \bar{v})^2$), siendo $e_i = v_i - \hat{v}_i$ el residuo instantáneo.

![Visualización 7](../results/graficos/07_grafico_residuos.png)

El diagnóstico residual de la **Visualización 7** evidencia tres comportamientos clave:

1. **Eliminación del sesgo estructural:** En el modelo lineal (panel superior izquierdo), el sesgo medio local exhibe una curva sistemática con sobreestimación en congestión extrema ($\bar{s}_{10} < 0.8\text{ m}$), subestimación en densidad intermedia ($\bar{s}_{10} \in [1.1, 1.8]\text{ m}$, alcanzando $+0.15\text{ m/s}$) y una deriva negativa creciente en flujo libre ($\bar{s}_{10} > 2.0\text{ m}$, hasta $-0.32\text{ m/s}$). En el modelo de Weidmann (panel superior derecho), el sesgo medio local permanece estabilizado en torno a $e = 0$ en todo el rango de espaciamientos.
2. **Heterocedasticidad y variabilidad inter-individual:** La banda de dispersión residual ($\pm 1\sigma$ local) aumenta con el espaciamiento: es acotada en alta congestión ($\sigma \approx 0.15\text{ m/s}$, donde la multitud restringe la movilidad de todos por igual) y se ensancha en régimen fluido ($\sigma \approx 0.42\text{ m/s}$), reflejando la heterogeneidad intrínseca de velocidades deseadas entre individuos. Esta dispersión natural a escala instantánea explica que el $R^2$ global sea $0.3699$ para Weidmann frente a $0.3332$ para el modelo lineal.
3. **Identificabilidad en ajustes por experimento aislado:** Al calibrar Weidmann individualmente dentro de un solo ensayo con rango estrecho de espaciamientos (p. ej., `Exp 01` en flujo libre o `Exp 06`), la relación local es prácticamente plana o rectilínea. En esos subconjuntos aislados, los tres parámetros $(v_0, T, l)$ pierden identificabilidad conjunta (exhibiendo alta colinealidad en $\text{Cov}(\hat{\boldsymbol{\theta}})$ o alcanzando las cotas de optimización), lo que confirma que la calibración rigurosa de modelos no lineales requiere integrar experimentos que cubran el espectro completo desde flujo libre hasta congestión severa.

### 4.4. Validación fuera de muestra sin fuga temporal

Dado que los fotogramas sucesivos de una trayectoria poseen alta autocorrelación temporal, una división aleatoria produciría fuga de información (*data leakage*) y métricas artificialmente optimistas. Para evaluar de forma honesta la capacidad de generalización, se ejecutaron dos esquemas independientes sin fuga:

1. **Partición por bloques temporales contiguos ($75\% / 25\%$):** Cada ensayo se dividió cronológicamente entrenando sobre el primer $75\%$ de los fotogramas ($N_{\text{train}} = 1{,}519{,}671$) y evaluando sobre el último $25\%$ contiguo nunca visto ($N_{\text{test}} = 386{,}513$).
2. **Validación cruzada entre experimentos completos (*Leave-One-Experiment-Out*):** Se ajustaron ambos modelos sobre ocho experimentos íntegros y se midió el error predictivo sobre el noveno ensayo completo reservado.

| Conjunto de evaluación | $N$ obs. | $\text{MSE}$ Lineal | $\text{RMSE}$ Lineal ($\text{m/s}$) | $R^2$ Lineal | $\text{MSE}$ Weidmann | $\text{RMSE}$ Weidmann ($\text{m/s}$) | $R^2$ Weidmann | Mejora $\text{RMSE}$ Weidmann |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ajuste global completo | 1,906,184 | 0.123641 | 0.351626 | 0.3332 | 0.116830 | 0.341804 | **0.3699** | $+2.79\%$ |
| Entrenamiento temporal (75%) | 1,519,671 | 0.125668 | 0.354497 | 0.3595 | 0.119064 | 0.345056 | **0.3932** | $+2.66\%$ |
| Prueba temporal contigua (25%) | 386,513 | 0.120230 | 0.346742 | 0.1545 | 0.110994 | 0.333157 | **0.2194** | **$+3.92\%$** |
| CV experimento: `uni_corr_500_01` (Flujo libre) | 12,195 | 1.137808 | 1.066681 | — | 0.388777 | 0.623520 | — | **$+41.55\%$** |
| CV experimento: `uni_corr_500_02` (Baja densidad) | 130,884 | 0.133951 | 0.365993 | — | 0.105435 | 0.324707 | — | **$+11.28\%$** |
| CV experimento: `uni_corr_500_03` (Subcrítico) | 128,291 | 0.239907 | 0.489803 | — | 0.213417 | 0.461971 | — | $+5.68\%$ |
| CV experimento: `uni_corr_500_05` (Densidad media) | 183,936 | 0.268227 | 0.517906 | — | 0.263712 | 0.513529 | — | $+0.85\%$ |
| CV experimento: `uni_corr_500_09` (Alta congestión) | 472,787 | 0.136974 | 0.370100 | — | 0.114540 | 0.338438 | — | **$+8.56\%$** |

*Cuadro 6: Desempeño dentro y fuera de muestra mediante bloques temporales contiguos ($75\%/25\%$) y validación cruzada entre ensayos completos (`modelos_metricas.csv` y `modelos_validacion_experimentos.csv`).*

Los resultados del Cuadro 6 confirman la superioridad predictiva y estructural del modelo de Weidmann:
- En la **prueba temporal contigua ($25\%$ final)**, Weidmann reduce el $\text{MSE}$ en un $7.68\%$ ($0.1110$ vs. $0.1202\text{ m}^2/\text{s}^2$) e incrementa el $R^2$ fuera de muestra en un **$+42.0\%$ relativo** ($0.2194$ frente a $0.1545$).
- En la **validación cruzada entre ensayos independientes**, la saturación asintótica de Weidmann evita la extrapolación explosiva del modelo lineal en los extremos de densidad: al reservar el ensayo de flujo libre `Exp 01`, el modelo lineal incurre en $\text{RMSE} = 1.0667\text{ m/s}$, mientras que Weidmann reduce el error a $0.6235\text{ m/s}$ (**$-41.55\%$**). De igual modo, al reservar el ensayo de máxima congestión `Exp 09`, Weidmann mejora el $\text{RMSE}$ fuera de muestra en un **$8.56\%$** ($0.3384$ vs. $0.3701\text{ m/s}$). En consecuencia, el modelo exponencial de Weidmann ofrece una representación físicamente consistente, parsimoniosa y estadísticamente superior para describir la interacción microscópica espaciamiento–velocidad.

---

## 5. Análisis de flujo y comparación de experimentos

### 5.1. Evolución temporal del flujo de cruce y comparación con la relación fundamental

Para estudiar la capacidad colectiva de transporte del corredor (Sección 8), la etapa `AnalisisEspacial` evalúa y contrasta dos definiciones físicamente distintas de flujo peatonal:

1. **Flujo de cruce transversal ($J$ y flujo específico de cruce $J_s$):** Medido directamente como la tasa de peatones $N$ cuyas trayectorias atraviesan la sección central $x = 0.0\text{ m}$ durante el intervalo efectivo de cruce $\Delta t$, tanto a nivel global como en ventanas temporales sucesivas de $\Delta t_w = 5.0\text{ s}$:
   $$J = \frac{N}{\Delta t} \quad [\text{peatones/s}], \qquad J_s = \frac{J}{W} \quad [\text{peatones/(m}\cdot\text{s)}], \quad W = 5.0\text{ m}$$
2. **Flujo específico por relación fundamental hidrodinámica ($q$):** Calculado en cada fotograma $t$ dentro del área central de referencia ($A = 40.0\text{ m}^2$) a partir del producto simultáneo entre la densidad instantánea $\rho(t) = N_{\text{ROI}}(t)/A$ y la rapidez espacial media $v_{\text{ROI}}(t)$:
   $$q(t) = \rho(t)\,v_{\text{ROI}}(t), \qquad \bar{q} = \langle \rho(t)\,v_{\text{ROI}}(t) \rangle_t \quad [\text{peatones/(m}\cdot\text{s)}]$$

| Experimento | $b_1 \to b_2$ (m) | $\bar{\rho}$ ($\text{p/m}^2$) | $\rho_{\max}$ ($\text{p/m}^2$) | $\bar{v}_p$ (m/s) | $v_{\text{inst}}$ (m/s) | Cruces $N$ | $J$ (p/s) | $J_s = J/W$ ($\text{p/m}\cdot\text{s}$) | $\bar{q} = \langle\rho v\rangle$ ($\text{p/m}\cdot\text{s}$) | Dif. $\bar{q}$ vs $J_s$ | $\bar{E}$ | % Detenido |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 01` | $1.0 \to 5.0$ | 0.247 | 0.425 | 1.462 | 1.447 | 140 | 2.018 | 0.404 | 0.366 | $-9.3\%$ | 0.980 | 1.09% |
| `Exp 02` | $2.0 \to 5.0$ | 0.690 | 0.975 | 1.192 | 1.175 | 760 | 4.137 | 0.827 | 0.814 | $-1.6\%$ | 0.984 | 0.12% |
| `Exp 03` | $5.0 \to 3.0$ | 1.258 | 1.800 | 0.945 | 0.922 | 915 | **6.040** | **1.208** | 1.173 | $-2.9\%$ | 0.978 | 3.09% |
| `Exp 04` | $4.0 \to 5.0$ | 1.699 | 2.450 | 0.747 | 0.690 | 907 | 6.004 | 1.201 | 1.174 | $-2.2\%$ | 0.959 | 0.63% |
| `Exp 05` | $5.0 \to 5.0$ | 1.816 | 2.425 | 0.722 | 0.667 | 915 | 5.882 | 1.176 | **1.208** | $+2.7\%$ | 0.951 | 1.18% |
| `Exp 06` | $4.0 \to 5.0$ | 1.959 | 2.500 | 0.646 | 0.599 | 899 | 5.625 | 1.125 | 1.113 | $-1.1\%$ | 0.940 | 1.52% |
| `Exp 07` | $5.0 \to 3.0$ | 2.100 | 2.700 | 0.544 | 0.495 | 913 | 4.737 | 0.947 | 0.985 | $+4.0\%$ | 0.909 | 7.22% |
| `Exp 08` | $2.0 \to 5.0$ | 2.303 | 3.125 | 0.519 | 0.438 | 909 | 4.461 | 0.892 | 0.955 | $+7.0\%$ | 0.899 | 15.79% |
| `Exp 09` | $5.0 \to 1.0$ | 2.500 | 3.200 | 0.330 | 0.191 | 353 | 1.286 | 0.257 | 0.441 | **$+71.4\%$** | 0.565 | 62.92% |

*Cuadro 5: Síntesis comparativa multi-experimento de densidad, velocidad, flujo de cruce, flujo específico fundamental y eficiencia (`comparacion_experimentos.csv`).*

![Visualización 8](../results/graficos/08_comparacion_flujo_densidad.png)

Los resultados del Cuadro 5 y la **Visualización 8** permiten establecer tres conclusiones cuantitativas sobre la dinámica colectiva:

1. **Diagrama fundamental y capacidad máxima del corredor:** A medida que la densidad media se incrementa diez veces desde $0.247\text{ p/m}^2$ (`Exp 01`) hasta $2.500\text{ p/m}^2$ (`Exp 09`), el flujo peatonal describe la curva cóncava clásica del diagrama fundamental (Visualización 8B). En régimen subcrítico ($\rho < 1.25\text{ p/m}^2$), el aumento de peatones domina sobre la leve caída de velocidad, elevando el flujo desde $2.02\text{ p/s}$ hasta alcanzar una **meseta de capacidad máxima** entre $\rho = 1.26$ y $1.82\text{ p/m}^2$ (`Exp 03`, `Exp 04` y `Exp 05`), con un máximo medido de **$J = 6.04\text{ peatones/s}$** ($J_s = 1.21\text{ p/(m}\cdot\text{s)}$). Superado $\rho \approx 1.95\text{ p/m}^2$ (régimen hipercrítico, `Exp 06`–`09`), la interferencia física entre individuos provoca una caída acelerada de la velocidad y un deterioro progresivo del flujo, que desciende a $4.46\text{ p/s}$ en `Exp 08` y colapsa drásticamente a **$1.29\text{ p/s}$** ($J_s = 0.257\text{ p/(m}\cdot\text{s)}$) en `Exp 09`.
2. **Concordancia y divergencia entre flujo de cruce ($J_s$) y relación fundamental ($q = \rho v$):** Si bien ambas magnitudes exhiben una correlación inter-experimento muy alta ($r = 0.983$), representan mediciones físicamente distintas: $J_s$ es una medición **lagrangiana/puntual de conteo** sobre una sección unidimensional ($x = 0\text{ m}$), mientras que $\bar{q} = \langle\rho v\rangle$ es un **promedio espacial euleriano** de la magnitud escalar de rapidez sobre un volumen bidimensional de $40\text{ m}^2$.
   - En **flujos espacialmente cuasi-homogéneos y unidireccionales (`Exp 02` a `Exp 08`)**, donde las trayectorias son altamente rectilíneas ($\bar{E} \ge 0.90$, es decir, $v_x \approx v$), ambas estimaciones coinciden con una diferencia relativa de apenas **$-2.9\%$ a $+7.0\%$** (en `Exp 01`, la diferencia de $-9.3\%$ se debe al transitorio de llenado/vaciado corto de solo $141$ peatones).
   - En **congestión extrema con cuello de botella (`Exp 09`)**, la relación fundamental sobreestima el flujo específico real de cruce en un **$+71.4\%$** ($\bar{q} = 0.441$ vs. $J_s = 0.257\text{ p/(m}\cdot\text{s)}$; y si se usara el producto macroscópico ingenuo $\bar{\rho}\cdot\bar{v}_p = 0.825$, la sobreestimación superaría el $+220\%$). Esta divergencia se explica por tres rupturas de compatibilidad espacio-temporal: (a) en el arco de congestión ($\bar{E} = 0.565$), gran parte de la rapidez escalar $v_i = \sqrt{v_x^2 + v_y^2}$ corresponde a movimientos transversales $v_y$ de rodeo y balanceo corporal que **no producen avance longitudinal neto** a través de $x = 0$; (b) el ancho efectivo de descarga está gobernado por el portal restringido $b_2 = 1.0\text{ m}$ y no por el ancho $W = 5.0\text{ m}$ del pasillo central; y (c) de los $439$ peatones presentes, solo $353$ llegan a cruzar $x = 0$ debido a la apertura de salidas laterales de emergencia ($y < 0$).
3. **Evolución temporal del flujo $J(t)$ (Visualización 8C):** La descomposición en ventanas de $\Delta t_w = 5.0\text{ s}$ muestra que `Exp 03` y `Exp 05` sostienen una meseta estacionaria de descarga de $6\text{--}8\text{ p/s}$ durante más de $125\text{ s}$ antes de la fase final de vaciado. En marcado contraste, `Exp 09` inicia con un flujo transitorio alto ($\sim 6.4\text{ p/s}$ en los primeros $15\text{ s}$ mientras el espacio aguas abajo de $x = 0$ aún está despejado), cae a $\sim 2.0\text{ p/s}$ cuando la cola del cuello de botella alcanza el centro del pasillo ($t \approx 25\text{ s}$), y sufre un **bloqueo total ($J(t) = 0.0\text{ p/s}$) durante más de un minuto continuo ($t \in [72, 135]\text{ s}$)** antes de reanudar una descarga intermitente final.

### 5.2. Comparación integral de condiciones experimentales, factores de confusión y limitaciones

Al integrar todas las dimensiones cuantificadas en los nueve ensayos, se observa una **correlación lineal negativa extraordinariamente fuerte entre densidad media y velocidad media entre experimentos ($r = -0.9960$ por peatón; $r = -0.9936$ instantánea)**, con una pendiente macroscópica de **$-0.471\text{ m/s}$ por cada $\text{peatón/m}^2$** de incremento en densidad (Visualización 8A). Asimismo, dentro de cada ensayo congestionado (`Exp 03` a `Exp 09`), las fluctuaciones temporales $\rho(t)$ vs. $v(t)$ mantienen correlaciones negativas consistentes ($r \in [-0.373, -0.679]$), mientras que en flujo libre (`Exp 01` y `Exp 02`) la correlación intra-experimento es positiva o nula ($r = +0.330$ y $+0.016$), confirmando que por debajo de $\rho \approx 0.7\text{ p/m}^2$ los peatones caminan a su velocidad libre deseada sin estorbarse mutuamente.

No obstante, un análisis científico riguroso exige **distinguir entre las relaciones estadísticas observadas y afirmaciones causales estrictas**, así como explicitar las limitaciones de los datos y procedimientos:

1. **Variables geométricas y operativas más allá de la densidad media:** La densidad dentro del ROI no fue fijada de manera independiente, sino inducida mediante combinaciones asimétricas de portales de entrada y salida ($b_1, b_2$). Por ejemplo, `Exp 03` y `Exp 07` comparten exactamente la misma geometría ($b_1 = 5.0\text{ m},\; b_2 = 3.0\text{ m}$), pero registran densidades medias distintas ($1.26$ vs. $2.10\text{ p/m}^2$) y velocidades distintas ($0.95$ vs. $0.54\text{ m/s}$), lo que indica que la **tasa de llegada aguas arriba** y la motivación/compactación del grupo en la zona de espera modulan el régimen alcanzado. De igual modo, en `Exp 09` la caída extrema del flujo no es causada únicamente por la densidad media del ROI ($2.50\text{ p/m}^2$, apenas un $8.5\%$ mayor que el $2.30\text{ p/m}^2$ de `Exp 08`), sino por la **condición de borde aguas abajo** ($b_2 = 1.0\text{ m}$ frente a $b_2 = 5.0\text{ m}$ en `Exp 08`), que impone un límite geométrico de descarga e induce formación de arcos estructurales.
2. **Limitaciones de los registros experimentales PeTrack:** (a) El seguimiento óptico rastrea la proyección de la **cabeza** y no el centro de masa pélvico del peatón, superponiendo oscilaciones posturales ($\sim 2\text{ Hz}$) sobre la rapidez traslacional e inflando la varianza instantánea y las aceleraciones tangenciales; (b) la discrepancia de frecuencia y formato en `Exp 02` ($25\text{ FPS}$, $z$ constante) respecto del resto ($16\text{ FPS}$, $z$ variable) modifica la resolución temporal del ruido de paso; (c) existen $213$ saltos ópticos espurios ($v > 5.0\text{ m/s}$) en bordes periféricos de cámara; y (d) la evacuación parcial por salidas de emergencia en `Exp 09` rompe la conservación estricta del flujo longitudinal dentro del corredor cerrado.
3. **Limitaciones de los procedimientos numéricos:** La diferenciación finita hacia adelante amplifica el ruido posicional a frecuencias altas ($\sigma_v \propto \text{FPS}\cdot\sigma_x$); el criterio IQR univariado confunde colas legítimas de distribuciones bimodales o asimétricas (como la salida del cuello de botella en `Exp 09`) con valores anómalos si no se acompaña de clasificación física; la media móvil causal introduce retardo de fase y pérdida de muestras iniciales; y las métricas macroscópicas promediadas sobre un ROI fijo de $40\text{ m}^2$ suavizan gradientes espaciales fuertes cuando coexisten subregiones estancadas ($7.8\text{ p/m}^2$) y zonas vacías dentro de la misma ventana espacial.

---

## 6. Discusión y conclusiones

> **[Espacio reservado para síntesis conjunta del equipo — Integración de hallazgos estadísticos, espaciales y de flujo (Secciones 3 y 5) con los resultados de ajuste y validación de los modelos Lineal y de Weidmann (Sección 4)]**

---

## 7. Referencias (Base Secciones 1, 2, 3 y 5)

- Forschungszentrum Jülich. (2018). *Pedestrian Dynamics Data Archive: Uni-directional Corridor Experiments (Corridor 500, `uni_corr_500_01`–`uni_corr_500_09`)*. https://ped.fz-juelich.de/db/doku.php?id=corridor5
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference (SciPy 2010)*, 56–61.
- - Pérez Prieto, J. A. (2019). *La librería científica Scipy*. Curso de Python para Astronomía, Instituto de Astrofísica de Canarias (IAC). https://research.iac.es/sieinvens/python-course/scipy.html
- Seyfried, A., Steffen, B., Klingsch, W., & Boltes, M. (2005). The fundamental diagram of pedestrian movement revisited. *Journal of Statistical Mechanics: Theory and Experiment*, 2005(10), P10002. https://doi.org/10.1088/1742-5468/2005/10/P10002
- Weidmann, U. (1993). *Transporttechnik der Fußgänger: Transporttechnische Eigenschaften des Fußgängerverkehrs (Literaturauswertung)*. Schriftenreihe des IVT Nr. 90, ETH Zürich. https://doi.org/10.3929/ethz-a-000687810
