# ==============================================================================
# Autor: Àngel Lahuerta Romero
# Asignatura: Diseño Avanzado de Algoritmos
# Universitat: UniPRO
# ==============================================================================
"""
geo_heuristic/geo_heuristic.py
------------------------------
Algoritmo geométrico rápido basado en VISIBILIDAD (Temas 5-7 y 6).

Los tramos entre puntos ya vienen del grafo de visibilidad (common/visibility.py):
son caminos mínimos que esquivan las zonas no-fly mediante tests de intersección
de segmentos. Sobre esa geometría se construyen rutas en tiempo casi
instantáneo con tres constructores y una mejora local:

  1. Vecino más cercano PONDERADO (Tema 6, heurística voraz): en cada paso se
     elige el destino que minimiza  dist/escala_d + lambda * riesgo/escala_r.
     Variar lambda recorre distintos compromisos distancia-riesgo.
  2. Barrido ANGULAR alrededor del hub (geométrico): ordena los destinos por
     ángulo polar, con varios puntos de arranque y ambos sentidos.
  3. 2-opt sobre cada ruta con la función escalarizada: invierte tramos de la
     permutación mientras mejore (elimina cruces entre tramos).

Todas las rutas evaluadas se filtran por dominancia y se devuelve la
aproximación al frente de Pareto. Complejidad: O(L * n^2) construcción +
O(L * n^2 * n) por pasada de 2-opt (L = nº de lambdas/variantes).
"""

import math
from core import nondominated

LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0]


def nn_weighted(inst, lam):
    """Vecino más cercano con coste combinado distancia + lam * riesgo."""
    sd, sr, _ = inst.scales
    left, cur, perm = set(inst.dest_ids), 0, []
    while left:
        nxt = min(left, key=lambda v: inst.D[cur][v] / sd + lam * inst.R[cur][v] / sr)
        perm.append(nxt)
        left.remove(nxt)
        cur = nxt
    return perm


def angular_sweeps(inst):
    """Rutas por barrido angular: orden polar alrededor del hub, rotado y
    recorrido en ambos sentidos."""
    hx, hy = inst.pts[0]
    order = sorted(inst.dest_ids,
                   key=lambda v: math.atan2(inst.pts[v][1] - hy, inst.pts[v][0] - hx))
    routes = []
    for sh in range(0, len(order), max(1, len(order) // 4)):
        rot = order[sh:] + order[:sh]
        routes.append(rot)
        routes.append(rot[::-1])
    return routes


def two_opt(inst, perm, w, max_passes=6):
    """
    2-opt de primera mejora sobre la función escalarizada f = sum w_i * f_i/escala_i.
    Para cada par (i, j) invierte el tramo perm[i..j]; se acepta si mejora.
    """
    best = list(perm)
    best_f = inst.scalar(inst.evaluate(best), w)
    n = len(best)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                f = inst.scalar(inst.evaluate(cand), w)
                if f < best_f - 1e-12:
                    best, best_f, improved = cand, f, True
        if not improved:
            break
    return best


def solve(inst, seed=0, improve=True):
    """Devuelve (frente, info). 'seed' se ignora: el algoritmo es determinista."""
    cands = [nn_weighted(inst, lam) for lam in LAMBDAS] + angular_sweeps(inst)
    if improve:
        # 2-opt con pesos coherentes con el lambda del constructor
        weights = [(1.0, lam, 0.3) for lam in LAMBDAS] + [(1.0, 1.0, 0.3)] * (len(cands) - len(LAMBDAS))
        cands = cands + [two_opt(inst, p, w) for p, w in zip(cands, weights)]
    sols = [(inst.evaluate(p), tuple(p)) for p in cands]
    front = nondominated(sols)
    return front, {"candidates": len(cands)}
