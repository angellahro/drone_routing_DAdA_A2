# ==============================================================================
# Autor: Àngel Lahuerta Romero
# Asignatura: Diseño Avanzado de Algoritmos
# Universitat: UniPRO
# ==============================================================================
"""
metaheuristic/metaheuristic.py
------------------------------
Metaheurística aleatorizada en dos fases (Temas 8 y 9):
  Fase 1 - NSGA-II sembrado con rutas de la heurística geométrica + aleatorias.
  Fase 2 - Refinamiento con simulated annealing de cada solución del frente.
El resultado es la frontera no dominada de la unión. Es estocástico ('seed').
"""

import math
import random
import time

from core import (weakly_dominates, dominates, nondominated,
                  fast_non_dominated_sort, crowding_distance)
from geo_heuristic import geo_heuristic

# ============================================================================
# Fase 2 · SIMULATED ANNEALING
# ----------------------------
# Simulated annealing (Tema 8) sobre permutaciones, con función escalarizada.
#
# Funcionamiento:
#   * Solución actual S; se propone un vecino S' con un movimiento aleatorio
#     (intercambio, inversión 2-opt o inserción).
#   * Aceptación (minimización):  p = exp(-(f(S') - f(S)) / T)
#         - si f(S') <= f(S) se acepta siempre
#         - si es peor se acepta con probabilidad p < 1  -> escapa de óptimos locales
#   * La temperatura T se enfría geométricamente (T <- alpha * T): al principio
#     se explora y al final solo se aceptan mejoras.
#   * Durante la búsqueda se guarda un archivo con TODAS las soluciones no
#     dominadas visitadas, así un único recocido aporta varios puntos al frente.
#
# Complejidad: O(iters * n) (cada evaluación del vecino cuesta O(n)).
# ============================================================================
def random_move(perm, rng):
    """Vecino aleatorio: swap, inversión de tramo (2-opt) o inserción."""
    p = list(perm)
    n = len(p)
    if n < 2:
        return p
    i, j = sorted(rng.sample(range(n), 2))
    t = rng.random()
    if t < 0.34:
        p[i], p[j] = p[j], p[i]
    elif t < 0.67:
        p[i:j + 1] = p[i:j + 1][::-1]
    else:
        x = p.pop(i)
        p.insert(j, x)
    return p


def anneal(inst, rng, start, w, iters=1500, t0=0.2, alpha=None):
    """
    Un recocido desde 'start' con pesos w. Devuelve lista de (vec, perm) no
    dominados encontrados. T inicial relativa (f está normalizada ~ 1).
    """
    alpha = alpha or (0.001 / t0) ** (1.0 / iters)   # T final = 0.001
    cur = list(start)
    cur_vec = inst.evaluate(cur)
    cur_f = inst.scalar(cur_vec, w)
    archive = [(cur_vec, tuple(cur))]
    T = t0
    for _ in range(iters):
        cand = random_move(cur, rng)
        vec = inst.evaluate(cand)
        f = inst.scalar(vec, w)
        delta = f - cur_f
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            cur, cur_vec, cur_f = cand, vec, f
            if not any(weakly_dominates(a[0], vec) for a in archive):
                archive = [a for a in archive if not dominates(vec, a[0])]
                archive.append((vec, tuple(cand)))
        T *= alpha
    return archive


# ============================================================================
# Fase 1 · NSGA-II
# ----------------
# NSGA-II (Deb et al.) para permutaciones de destinos (Temas 8 y 9).
#
# Cada generación:
#   1. Selección por torneo binario con el operador de "crowded comparison":
#      gana el de menor rango de Pareto; a igualdad, el de mayor crowding distance.
#   2. Cruce OX (order crossover): copia un tramo de un padre y completa con el
#      orden del otro; mantiene la permutación válida.
#   3. Mutación: swap / inversión / inserción (mismos movimientos que SA).
#   4. Selección ambiental sobre padres+hijos (elitismo, sin duplicados): se llenan los frentes
#      F0, F1... mediante fast non-dominated sorting y el último se recorta por
#      crowding distance (preserva la diversidad de la frontera).
#
# Complejidad por generación: O(M * P^2) por el ordenamiento no dominado
# (M = 3 objetivos, P = tamaño de población).
# ============================================================================
def order_crossover(a, b, rng):
    n = len(a)
    i, j = sorted(rng.sample(range(n), 2)) if n > 1 else (0, 0)
    hole = set(a[i:j + 1])
    rest = [x for x in b if x not in hole]
    return rest[:i] + a[i:j + 1] + rest[i:]


def run_nsga2(inst, rng, pop_size=60, gens=80, seeds=None, time_limit=None):
    """Devuelve la lista de (vec, perm) no dominados de la última población."""
    t0 = time.perf_counter()
    cache = {}

    def ev(p):
        key = tuple(p)
        if key not in cache:
            cache[key] = inst.evaluate(p)
        return cache[key]

    pop = [list(s) for s in (seeds or [])][:pop_size]
    while len(pop) < pop_size:
        p = inst.dest_ids[:]
        rng.shuffle(p)
        pop.append(p)

    def rank_and_crowd(population):
        vecs = [ev(p) for p in population]
        rank, crowd = {}, {}
        for r, fr in enumerate(fast_non_dominated_sort(vecs)):
            cd = crowding_distance(vecs, fr)
            for i in fr:
                rank[i], crowd[i] = r, cd[i]
        return vecs, rank, crowd

    for _ in range(gens):
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
        vecs, rank, crowd = rank_and_crowd(pop)

        def tournament():
            a, b = rng.sample(range(len(pop)), 2)
            if rank[a] != rank[b]:
                return pop[a] if rank[a] < rank[b] else pop[b]
            return pop[a] if crowd[a] >= crowd[b] else pop[b]

        children = []
        while len(children) < pop_size:
            c = order_crossover(tournament(), tournament(), rng) \
                if rng.random() < 0.9 else list(tournament())
            if rng.random() < 0.4:
                c = random_move(c, rng)
            children.append(c)

        # Eliminar duplicados (mismo vector de objetivos): evitan que la
        # población se llene de copias y colapse la diversidad.
        seen, union = set(), []
        for p in pop + children:
            key = ev(p)
            if key not in seen:
                seen.add(key)
                union.append(p)
        uvecs = [ev(p) for p in union]
        new = []
        for fr in fast_non_dominated_sort(uvecs):
            if len(new) + len(fr) <= pop_size:
                new += fr
            else:
                cd = crowding_distance(uvecs, fr)
                fr = sorted(fr, key=lambda i: -cd[i])
                new += fr[:pop_size - len(new)]
                break
        pop = [union[i] for i in new]
        while len(pop) < pop_size:          # reponer con permutaciones aleatorias
            p = inst.dest_ids[:]
            rng.shuffle(p)
            pop.append(p)

    return nondominated([(ev(p), tuple(p)) for p in pop])


# ============================================================================
# Solver completo (fase 1 + fase 2)
# ============================================================================
def solve(inst, seed=0, pop_size=80, gens=120, sa_iters=1500, use_geo_seeds=True):
    rng = random.Random(seed)
    seeds = []
    if use_geo_seeds:
        gfront, _ = geo_heuristic.solve(inst, improve=True)   # semillas ya mejoradas con 2-opt
        seeds = [list(p) for _, p in gfront]

    front = run_nsga2(inst, rng, pop_size=pop_size, gens=gens, seeds=seeds)

    refined = list(front)
    for _, perm in front:
        w = [rng.random() + 0.05 for _ in range(3)]
        s = sum(w)
        w = [x / s for x in w]
        refined += anneal(inst, rng, perm, w, iters=sa_iters)
    final = nondominated(refined)
    return final, {"nsga2_front": len(front), "final_front": len(final)}
