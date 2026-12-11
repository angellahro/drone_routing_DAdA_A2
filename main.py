# ==============================================================================
# Autor: Àngel Lahuerta Romero
# Asignatura: Diseño Avanzado de Algoritmos
# Universitat: UniPRO
# ==============================================================================
"""
main.py  -  ÚNICO punto de entrada del proyecto.

    python3 main.py

Con esa sola llamada se ejecuta TODO el flujo:
  1. Si la carpeta instances/ no contiene ningún .json, se GENERAN las
     instancias N = 10, 15, 20 y 25 (>= 3 polígonos no-fly cada una).
  2. Sobre cada instancia se ejecutan los tres enfoques:
        exact_bb/        Branch-and-Bound multiobjetivo (poda por cotas)
        geo_heuristic/   visibilidad + constructivos + 2-opt
        metaheuristic/   NSGA-II + simulated annealing
  3. Para cada algoritmo se mide: tiempo medio (5 réplicas), memoria pico y
     calidad de la frontera de Pareto (hipervolumen y diversidad).
  4. Se guardan en results/: time_vs_N.png (escala log), hypervolume.png,
     diversity.png, pareto_front_N<n>.png (frente de Pareto de cada instancia)
     y benchmark_summary.json (tiempo, memoria pico, hipervolumen, diversidad
     y frente de Pareto aproximado de cada algoritmo).

Opciones (todas opcionales):
    --instance FICHERO.json   ejecutar solo esa instancia (admite cualquier .json)
    --reps N                  réplicas por algoritmo (por defecto 5)
    --bb-time SEG             límite de tiempo del Branch-and-Bound (por defecto 10)
"""

import argparse
import glob
import json
import math
import os
import random
import re
import statistics as st
import time
import tracemalloc

from core import (Instance, point_in_polygon, dist, normalize_fronts,
                  hypervolume, diversity, plot_fronts, plt)
from exact_bb import exact_bb
from geo_heuristic import geo_heuristic
from metaheuristic import metaheuristic

INSTANCES_DIR = "instances"
RESULTS_DIR = "results"
SIZES = (10, 15, 20, 25)
AREA = 100.0

# nombre en carpeta -> módulo solver
ALGOS = {"exact_bb": exact_bb,
         "geo_heuristic": geo_heuristic,
         "metaheuristic": metaheuristic}


# ==============================================================================
# 1) GENERACIÓN DE INSTANCIAS (si no existen)
# ==============================================================================
def random_convex_polygon(rng, cx, cy, radius, sides):
    """Polígono convexo: vértices en ángulos crecientes con radio similar."""
    base = rng.uniform(0, 2 * math.pi)
    pts = []
    for i in range(sides):
        ang = base + 2 * math.pi * i / sides + rng.uniform(-0.15, 0.15)
        r = radius * rng.uniform(0.85, 1.0)
        pts.append([round(cx + r * math.cos(ang), 3),
                    round(cy + r * math.sin(ang), 3)])
    return pts


def make_instance(n, seed):
    """
    Mapa de 100x100 con hub central, n destinos, estaciones de recarga,
    polígonos no-fly convexos sin solaparse (3 para N<=15, 4 si N>15) y zonas
    sensibles que penalizan el riesgo. Semilla fija => instancias reproducibles.
    """
    rng = random.Random(seed)
    hub = [AREA / 2, AREA / 2]

    polys, centers = [], []
    n_poly = 3 if n <= 15 else 4
    while len(polys) < n_poly:
        cx, cy, r = rng.uniform(15, 85), rng.uniform(15, 85), rng.uniform(7, 12)
        if dist((cx, cy), hub) < r + 8:
            continue
        if any(dist((cx, cy), c) < r + cr + 6 for c, cr in centers):
            continue
        centers.append(((cx, cy), r))
        polys.append(random_convex_polygon(rng, cx, cy, r, rng.randint(4, 6)))

    def free(p):  # fuera de todo no-fly y con holgura
        return (not any(point_in_polygon(tuple(p), poly) for poly in polys)
                and all(dist(p, c) > cr + 2 for c, cr in centers))

    n_st = 4 if n <= 15 else 5
    stations = []
    for ax, ay in [(20, 20), (80, 20), (20, 80), (80, 80), (50, 15)][:n_st]:
        while True:
            p = [round(ax + rng.uniform(-8, 8), 3), round(ay + rng.uniform(-8, 8), 3)]
            if free(p):
                stations.append(p)
                break

    dests = []
    while len(dests) < n:
        p = [round(rng.uniform(3, AREA - 3), 3), round(rng.uniform(3, AREA - 3), 3)]
        if free(p) and dist(p, hub) > 4:
            dests.append(p)

    zones = [{"center": [round(rng.uniform(10, 90), 2), round(rng.uniform(10, 90), 2)],
              "radius": round(rng.uniform(10, 18), 2),
              "weight": round(rng.uniform(0.5, 2.0), 2)}
             for _ in range(rng.randint(3, 5))]

    return {"name": f"instance_N{n}", "seed": seed, "hub": hub, "destinations": dests,
            "stations": stations, "no_fly": polys, "risk_zones": zones,
            "battery_rate": 1.0}


def ensure_instances(folder):
    """Crea la carpeta y genera las instancias solo si no hay ningún .json."""
    os.makedirs(folder, exist_ok=True)
    if glob.glob(os.path.join(folder, "*.json")):
        return
    print(f"[instancias] '{folder}/' vacía: generando N = {', '.join(map(str, SIZES))}")
    for n in SIZES:
        path = os.path.join(folder, f"instance_N{n}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(make_instance(n, seed=1000 + n), f, indent=1)
        print(f"   {path}")


def sort_key(path):
    digits = re.findall(r"\d+", os.path.basename(path))
    return (int(digits[0]) if digits else 0, path)


# ==============================================================================
# 2) EJECUCIÓN DE ALGORITMOS Y EXPERIMENTOS
# ==============================================================================
def run_algo(name, inst, seed, bb_time):
    """Ejecuta un algoritmo y devuelve (frente, info, segundos)."""
    mod = ALGOS[name]
    t = time.perf_counter()
    if name == "exact_bb":
        front, info = mod.solve(inst, seed=seed, time_limit=bb_time)
    else:
        front, info = mod.solve(inst, seed=seed)
    return front, info, time.perf_counter() - t


def run_instance(inst, reps, bb_time, out):
    """
    Evalúa los tres algoritmos en una instancia. Devuelve una fila por algoritmo
    con tiempo, memoria pico, tamaño de frente, hipervolumen y diversidad.
    """
    print(f"\n### {inst.name}: {inst.n} destinos, {len(inst.station_ids)} estaciones, "
          f"{len(inst.polys)} zonas no-fly, batería B={inst.B:.1f}")
    data = {}
    for name in ALGOS:
        times, fronts, last, completed = [], [], None, None
        for rep in range(reps):                      # réplicas con semilla distinta
            front, info, secs = run_algo(name, inst, rep, bb_time)
            times.append(secs)
            fronts.append([v for v, _ in front])
            last = front
            if name == "exact_bb":
                completed = info["completed"]
        tracemalloc.start()                          # memoria pico (ejecución aparte)
        run_algo(name, inst, 0, bb_time)
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        data[name] = {"times": times, "fronts": fronts, "last": last,
                      "peak": peak, "completed": completed}
        print(f"  {name:14s} t medio={st.mean(times):7.3f}s  pico={peak:6.2f} MB  "
              f"|frente|={len(last)}" +
              ("" if completed in (None, True) else "  (B&B cortado por tiempo)"))

    # Métricas de calidad con normalización común (ideal/nadir de la unión)
    norm, ref = normalize_fronts([f for d in data.values() for f in d["fronts"]])
    rows, idx = [], 0
    for name, d in data.items():
        hvs, divs = [], []
        for _ in d["fronts"]:
            hvs.append(hypervolume(norm[idx], ref))
            divs.append(diversity(norm[idx]))
            idx += 1
        rows.append({"instancia": inst.name, "N": inst.n, "algoritmo": name,
                     "tiempo_medio_s": round(st.mean(d["times"]), 4),
                     "tiempo_std_s": round(st.pstdev(d["times"]), 4),
                     "memoria_pico_MB": round(d["peak"], 3),
                     "tam_frente": len(d["last"]),
                     "hipervolumen": round(st.mean(hvs), 5),
                     "hipervolumen_std": round(st.pstdev(hvs), 5),
                     "diversidad": round(st.mean(divs), 5),
                     "bb_completo": "" if d["completed"] is None else d["completed"],
                     "frente_pareto": [{"distancia": round(v[0], 3), "riesgo": round(v[1], 3),
                                        "recargas": v[2]} for v, _ in d["last"]]})
    plot_fronts({n: d["last"] for n, d in data.items()},
                os.path.join(out, f"pareto_front_N{inst.n}.png"),
                f"Frente de Pareto aproximado - N={inst.n}")
    return rows


def make_charts(rows, out):
    """Tiempo vs N (log), hipervolumen y diversidad por técnica."""
    algos, sizes = list(ALGOS), sorted({r["N"] for r in rows})

    def val(n, a, key):
        return next(r[key] for r in rows if r["N"] == n and r["algoritmo"] == a)

    fig, ax = plt.subplots(figsize=(7, 5))
    for a in algos:
        ax.plot(sizes, [val(n, a, "tiempo_medio_s") for n in sizes], "o-", label=a)
    ax.set_yscale("log")
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_title("Tiempo vs N")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.savefig(os.path.join(out, "time_vs_N.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    for key, err, fname, label in [
            ("hipervolumen", "hipervolumen_std", "hypervolume.png", "Hipervolumen dominado (normalizado)"),
            ("diversidad", None, "diversity.png", "Diversidad: distancia media entre soluciones")]:
        fig, ax = plt.subplots(figsize=(7, 5))
        w = 0.8 / len(algos)
        for i, a in enumerate(algos):
            ax.bar([k + i * w for k in range(len(sizes))],
                   [val(n, a, key) for n in sizes], w,
                   yerr=[val(n, a, err) for n in sizes] if err else None,
                   capsize=3, label=a)
        ax.set_xticks([k + w for k in range(len(sizes))])
        ax.set_xticklabels([f"N={n}" for n in sizes])
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
        fig.savefig(os.path.join(out, fname), dpi=130, bbox_inches="tight")
        plt.close(fig)


# ==============================================================================
# 3) PROGRAMA PRINCIPAL
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Planificación multiobjetivo de drones")
    ap.add_argument("--instance", help="ejecutar solo este archivo .json")
    ap.add_argument("--reps", type=int, default=5, help="réplicas por algoritmo")
    ap.add_argument("--bb-time", type=float, default=10.0,
                    help="límite de tiempo (s) del Branch-and-Bound")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.instance:
        files = [args.instance]
    else:
        ensure_instances(INSTANCES_DIR)
        files = sorted(glob.glob(os.path.join(INSTANCES_DIR, "*.json")), key=sort_key)

    rows = []
    for path in files:
        rows += run_instance(Instance.load(path), args.reps, args.bb_time, RESULTS_DIR)

    summary = {}
    for r in rows:
        summary.setdefault(r["instancia"], {})[r["algoritmo"]] = {
            k: v for k, v in r.items() if k not in ("instancia", "algoritmo")}
    json_path = os.path.join(RESULTS_DIR, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 86)
    print(f"{'instancia':<14}{'algoritmo':<15}{'t medio (s)':>12}{'mem pico (MB)':>15}"
          f"{'hipervol.':>11}{'divers.':>9}{'|frente|':>9}")
    for r in rows:
        print(f"{r['instancia']:<14}{r['algoritmo']:<15}{r['tiempo_medio_s']:>12.3f}"
              f"{r['memoria_pico_MB']:>15.2f}{r['hipervolumen']:>11.3f}"
              f"{r['diversidad']:>9.3f}{r['tam_frente']:>9}")
    if len({r["N"] for r in rows}) > 1:
        make_charts(rows, RESULTS_DIR)
    print(f"\n[OK] Resultados en '{RESULTS_DIR}/' (gráficas, frentes de Pareto y benchmark_summary.json)")


if __name__ == "__main__":
    main()
