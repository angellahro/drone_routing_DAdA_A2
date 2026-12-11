# drone_routing_DAdA_A2

**Autor:** Àngel Lahuerta Romero  
**Asignatura:** Diseño Avanzado de Algoritmos  
**Universidad:** UniPRO  
**Actividad:** 2 (A2) · Planificación multiobjetivo de rutas de drones en entornos urbanos

---

## 📌 Descripción del proyecto

Este proyecto implementa y evalúa empíricamente tres técnicas de resolución para un
problema de **distribución urbana con drones** modelado como **optimización
combinatoria multiobjetivo sobre un grafo dirigido ponderado**.

Un dron parte del *hub* central, debe visitar **una sola vez** cada punto de entrega y
regresar al hub (circuito hamiltoniano), pudiendo recargar batería en estaciones
intermedias y sin sobrevolar **zonas restringidas (no-fly)** definidas por polígonos.

Se minimizan simultáneamente tres objetivos en conflicto:

| Objetivo | Descripción |
|---|---|
| **f₁ · Distancia total** | Longitud acumulada de la ruta (incluye los rodeos para esquivar zonas no-fly). |
| **f₂ · Riesgo acumulado** | Penalización por volar cerca de zonas sensibles (hospitales, colegios…). |
| **f₃ · Paradas de recarga** | Número de veces que el dron debe recargar la batería. |

Al ser objetivos contrapuestos no existe una única solución óptima, sino un conjunto de
soluciones de compromiso: la **frontera de Pareto**. Cada algoritmo devuelve una
aproximación de dicha frontera.

---

## 🎯 Objetivos de la actividad y dónde se cubren

| Requisito del enunciado | Implementación |
|---|---|
| Modelar el problema como optimización combinatoria sobre grafos dirigidos ponderados con pesos vectoriales `⟨distancia, riesgo, consumo⟩` | `core.py` · clase `Instance` |
| Evitar intersecciones con zonas no-fly (tests de intersección de segmentos) | `core.py` · geometría + grafo de visibilidad |
| Manejo simultáneo de varios objetivos con frontera de Pareto / NSGA-II | `core.py` (dominancia, ordenación no dominada, *crowding*) y `metaheuristic/` |
| Enfoque 1: Backtracking / Branch-and-Bound con poda guiada por cotas | `exact_bb/exact_bb.py` |
| Enfoque 2: algoritmo geométrico (visibilidad e intersección de segmentos) | `geo_heuristic/geo_heuristic.py` |
| Enfoque 3: metaheurística aleatorizada (simulated annealing) | `metaheuristic/metaheuristic.py` |
| Tres carpetas `exact_bb/`, `geo_heuristic/`, `metaheuristic/` | ✔ |
| Ejecución con **un solo comando** y aceptar instancias `.json` | `python3 main.py` (+ `--instance fichero.json`) |
| ≥ 4 instancias con N = 10, 15, 20, 25 destinos y ≥ 3 polígonos no-fly | Generadas automáticamente por `main.py` |
| Tiempo medio (5 réplicas), memoria pico y aproximación a la frontera de Pareto | `main.py` → `benchmark_summary.json` |
| Gráficas: tiempo vs N (escala log), hipervolumen y diversidad de la frontera | `results/` |

---

## ⚙️ Modelo formal

**Nodos clave:** `0` = hub · `1..N` = destinos · `N+1..N+S` = estaciones de recarga.

**Pesos vectoriales.** Para cada par de nodos clave el peso es
`w(u,v) = ⟨distancia, riesgo, consumo⟩`, calculado sobre el **camino más corto del grafo
de visibilidad** (ver más abajo), por lo que cada tramo es siempre factible:

- *distancia*: longitud euclídea del camino.
- *riesgo*: `Σ_z peso_z · longitud · max(0, 1 − d(centro_z, tramo) / radio_z)`, con `d` la
  distancia punto-segmento.
- *consumo*: `distancia · tasa_consumo`.

**Zonas no-fly.** Polígonos convexos. Un tramo está bloqueado si cruza propiamente algún
lado o tiene puntos de muestra estrictamente en el interior. Las esquinas de los
polígonos (infladas 1 unidad hacia fuera) actúan como *waypoints* para rodearlos.

**Solución.** Una permutación de los N destinos. Las recargas no se codifican: las inserta
de forma determinista el decodificador (`Instance.advance`):

- Capacidad de batería `B = 2 · max(consumo entre nodos clave)`.
- Se vuela directo si, al llegar, la batería cubre la *reserva* del destino (consumo hasta
  la estación más cercana).
- En caso contrario se desvía por la estación `s` alcanzable que minimice
  `dist(cur,s) + dist(s,v)` y se recarga al 100 %. Con esta capacidad toda permutación
  produce una ruta factible.

---

## 🧠 Algoritmos

### 1. Exacto · Branch & Bound multiobjetivo (`exact_bb/exact_bb.py`)
Backtracking sobre el árbol de permutaciones con **poda guiada por cotas**. Para cada ruta
parcial se calcula una cota inferior del vector de costes de cualquier compleción (cada
nodo pendiente y el hub deben "entrarse" al menos una vez con coste mínimo); si un punto
del archivo de Pareto domina débilmente esa cota, se poda la rama. Se expanden primero los
hijos más cercanos y el archivo se siembra con una solución de vecino más cercano.
Tiene **límite de tiempo** (por defecto 10 s): con N pequeño termina y es exacto respecto
al modelo; con N grande devuelve la mejor aproximación hallada (`bb_completo: false`).

### 2. Heurístico geométrico (`geo_heuristic/geo_heuristic.py`)
Construcción rápida sobre el grafo de visibilidad: **vecino más cercano ponderado**
(`dist + λ·riesgo`, con 8 valores de λ), **barrido angular** (ordenación polar) alrededor
del hub y mejora **2-opt** escalarizada. Se filtran las rutas por dominancia. Determinista.

### 3. Metaheurístico (`metaheuristic/metaheuristic.py`)
Dos fases estocásticas: **NSGA-II** (cruce OX, mutación, *fast non-dominated sorting* y
*crowding distance*) sembrado con las rutas del heurístico, y **refinamiento con
Simulated Annealing** de cada solución del frente con pesos aleatorios (aceptación
`exp(−Δf/T)`, enfriamiento geométrico). Se devuelve la frontera no dominada de la unión.

---

## 📏 Métricas de evaluación

- **Tiempo medio** sobre 5 réplicas (semilla distinta por réplica) y su desviación típica.
- **Memoria pico** (`tracemalloc`) medida en una ejecución aparte para no distorsionar tiempos.
- **Hipervolumen dominado:** volumen del espacio de objetivos dominado por la frontera,
  respecto al punto de referencia (1,1; 1,1; 1,1), con objetivos **normalizados** usando
  el ideal/nadir de la unión de todas las fronteras de cada instancia (máximo teórico 1,331).
  Mayor es mejor. Su desviación típica entre réplicas mide la **robustez estocástica**.
- **Diversidad:** distancia euclídea media entre todas las soluciones de la frontera
  (espacio normalizado).

---

## 📂 Estructura del proyecto

Tal y como queda al descomprimir `drone_routing_DAdA_A2.zip`:

```text
drone_routing_DAdA_A2/
│
├── exact_bb/
│   └── exact_bb.py            # Enfoque 1: Branch & Bound multiobjetivo
│
├── geo_heuristic/
│   └── geo_heuristic.py       # Enfoque 2: heurística geométrica (visibilidad + 2-opt)
│
├── metaheuristic/
│   └── metaheuristic.py       # Enfoque 3: NSGA-II + Simulated Annealing
│
├── core.py                    # Geometría 2D, grafo de visibilidad, modelo de la instancia,
│                              #   utilidades de Pareto, métricas y gráfica de frentes
├── main.py                    # ÚNICO punto de entrada: genera instancias, ejecuta y mide
├── README.md                  # Esta guía
│
├── instances/                 # (vacía) Se rellena con las instancias .json al ejecutar
└── results/                   # (vacía) Se rellena con gráficas y resumen al ejecutar
```

---

## 🛠️ Guía paso a paso (Visual Studio Code)

### Paso 1 · Descomprimir y abrir el proyecto
1. Descomprime `drone_routing_DAdA_A2.zip` (por ejemplo en el Escritorio).
2. Abre **Visual Studio Code** → **Archivo > Abrir carpeta…** (*File > Open Folder…*).
3. Selecciona la carpeta `drone_routing_DAdA_A2` y confirma.
4. Abre la terminal integrada: menú **Terminal > Nueva terminal** (atajo ``Ctrl + ` ``).

### Paso 2 · Comprobar que Python 3 está instalado
En la terminal integrada ejecuta:

```bash
python3 --version        # macOS / Linux
py --version             # Windows (si falla, prueba: python --version)
```

Debe mostrar una versión **3.10 o superior** (por ejemplo `Python 3.12.3`).

**Si el comando no existe o la versión es inferior:**
- **macOS:** descarga el instalador desde <https://www.python.org/downloads/> o ejecuta
  `brew install python` si usas Homebrew.
- **Windows:** descarga el instalador desde <https://www.python.org/downloads/> y marca
  **«Add python.exe to PATH»** durante la instalación.
- Cierra y vuelve a abrir VS Code y repite la comprobación.

### Paso 3 · Instalar la extensión de Python en VS Code
1. Abre el panel de extensiones: ``Cmd + Shift + X`` (macOS) · ``Ctrl + Shift + X`` (Windows/Linux).
2. Busca **Python** (editor: *Microsoft*, id `ms-python.python`) y pulsa **Install**.
3. Selecciona el intérprete: ``Cmd/Ctrl + Shift + P`` → **Python: Select Interpreter** →
   elige el Python 3 instalado (o el del entorno virtual del paso siguiente).

### Paso 4 · Crear el entorno virtual e instalar la dependencia
Desde la carpeta del proyecto, en la terminal integrada:

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install matplotlib

# Windows (PowerShell)
py -m venv venv
venv\Scripts\Activate.ps1
pip install matplotlib
```

La única dependencia externa es **matplotlib** (instala `numpy` automáticamente). El resto
del proyecto usa solo la biblioteca estándar de Python. Si PowerShell bloquea la
activación: `Set-ExecutionPolicy -Scope Process RemoteSigned` y repite.

### Paso 5 · Ejecutar el proyecto
Con el entorno virtual activo (el prompt muestra `(venv)`):

```bash
python3 main.py        # en Windows: python main.py
```

Esa única llamada **genera las instancias** (si `instances/` está vacía), **ejecuta los
tres algoritmos**, **mide** tiempo, memoria y calidad, y **guarda los resultados**.
La ejecución completa tarda aproximadamente **4–6 minutos** (el B&B consume su límite de
10 s por réplica en las instancias grandes). Para una prueba rápida:

```bash
python3 main.py --reps 2 --bb-time 3
```

---

## 📊 Salidas generadas

Al terminar, la consola muestra una tabla resumen (tiempo medio, memoria pico,
hipervolumen, diversidad y tamaño del frente) y se crean:

**`instances/`** – cuatro instancias reproducibles (semilla fija):
`instance_N10.json`, `instance_N15.json`, `instance_N20.json`, `instance_N25.json`.

**`results/`**

| Archivo | Contenido |
|---|---|
| `time_vs_N.png` | Tiempo medio de cada técnica frente a N (escala logarítmica). |
| `hypervolume.png` | Hipervolumen dominado por cada técnica (con desviación entre réplicas). |
| `diversity.png` | Diversidad de la frontera (distancia media entre soluciones). |
| `pareto_front_N10.png` … `pareto_front_N25.png` | Aproximación a la frontera de Pareto de cada técnica: distancia vs riesgo; el tamaño del marcador indica las paradas de recarga. |
| `benchmark_summary.json` | Métricas numéricas por instancia y algoritmo (tiempo medio y desviación, **memoria pico**, hipervolumen, diversidad, indicador de terminación del B&B) y los puntos de cada frente de Pareto. |

---

## 🔧 Opciones de ejecución

| Opción | Descripción | Por defecto |
|---|---|---|
| `--instance FICHERO.json` | Ejecuta solo esa instancia (admite cualquier `.json` con el mismo formato). | todas las de `instances/` |
| `--reps N` | Réplicas por algoritmo. | 5 |
| `--bb-time SEG` | Límite de tiempo del Branch & Bound. | 10 |

Si `instances/` ya contiene archivos `.json`, se usan tal cual (no se regeneran). Para
regenerarlas, basta con vaciar la carpeta.

**Formato de instancia `.json`:** `hub`, `destinations`, `stations` (listas de `[x, y]`),
`no_fly` (lista de polígonos), `risk_zones` (`center`, `radius`, `weight`) y
`battery_rate`.

---

## ⚠️ Notas y limitaciones

- El B&B es exacto **respecto al modelo** (recargas decididas por el decodificador
  determinista) y solo termina con N pequeño; con N ≥ 15 actúa como método *anytime*.
- Las zonas no-fly deben ser polígonos **convexos** (las esquinas se inflan desde el centroide).
- Los resultados del metaheurístico dependen de la semilla; la robustez se refleja en
  `hipervolumen_std`.

## 🩺 Solución de problemas

| Síntoma | Solución |
|---|---|
| `python3: command not found` | Instalar Python (Paso 2) y reiniciar VS Code. |
| `ModuleNotFoundError: matplotlib` | Activar el entorno virtual e instalar: `pip install matplotlib`. |
| `ModuleNotFoundError: core` | Ejecutar desde la carpeta raíz del proyecto (`drone_routing_DAdA_A2`). |
| VS Code no detecta el intérprete | ``Cmd/Ctrl + Shift + P`` → *Python: Select Interpreter*. |
