# ==============================================================================
# Autor: Àngel Lahuerta Romero
# Asignatura: Diseño Avanzado de Algoritmos
# Universitat: UniPRO
# ==============================================================================
"""
exact_bb/exact_bb.py
--------------------
Backtracking / Branch-and-Bound MULTIOBJETIVO (Tema 4).

Espacio de búsqueda: árbol de permutaciones de destinos (vuelta atrás). Cada
nodo del árbol es una ruta parcial hub -> d1 -> ... -> dk.

Poda guiada por cotas:
  Para cada nodo se calcula un vector COTA INFERIOR de lo que costará, como
  mínimo, cualquier compleción:
      cota = ( dist_acum + sum_{w pendiente} minIn_D[w],
               riesgo_acum + sum_{w pendiente} minIn_R[w],
               recargas_acum )
  (cada nodo pendiente, y el hub final, tiene que ser "entrado" al menos una
  vez; minIn es el tramo de entrada más barato posible). Si algún punto del
  ARCHIVO de Pareto domina débilmente esa cota, ninguna compleción puede ser
  no-dominada y se poda la rama.

Estrategia de ramificación: se expanden primero los hijos más cercanos (vecino
más cercano), lo que encuentra buenas soluciones pronto y endurece la poda.
El archivo se inicializa con rutas voraces para podar desde el primer nodo.

Complejidad: exponencial O(n!) en el peor caso. Por eso se admite un límite de
tiempo: si se agota, el resultado es una aproximación ("anytime") y se informa
con completed=False. Con N <= 10-12 suele terminar y es el óptimo exacto del
modelo (decodificador de recargas determinista).
"""

import time
from core import dominates, weakly_dominates


class _Timeout(Exception):
    pass


def solve(inst, seed=0, time_limit=10.0, seeds=None):
    """
    Devuelve (frente, info). frente = lista de (vec, perm) no dominados.
    'seeds' = permutaciones iniciales para sembrar el archivo.
    """
    t0 = time.perf_counter()
    archive = []          # lista de (vec, perm) no dominados
    stats = {"nodes": 0, "pruned": 0}

    def try_add(vec, perm):
        if any(weakly_dominates(a[0], vec) for a in archive):
            return
        archive[:] = [a for a in archive if not dominates(vec, a[0])]
        archive.append((vec, tuple(perm)))

    def pruned_by_archive(bound):
        return any(weakly_dominates(a[0], bound) for a in archive)

    # --- siembra: vecino más cercano + algunas permutaciones sencillas
    base = inst._nn_perm()
    try_add(inst.evaluate(base), base)
    for s in (seeds or []):
        try_add(inst.evaluate(s), s)

    n = inst.n
    remD0 = sum(inst.minInD[w] for w in inst.dest_ids) + inst.minInD[0]
    remR0 = sum(inst.minInR[w] for w in inst.dest_ids) + inst.minInR[0]

    def dfs(cur, b, d, r, k, perm, left, remD, remR):
        stats["nodes"] += 1
        if stats["nodes"] % 512 == 0 and time.perf_counter() - t0 > time_limit:
            raise _Timeout
        if not left:                       # ruta completa: volver al hub
            dd, dr, dk, _, _ = inst.advance(cur, b, 0)
            try_add((d + dd, r + dr, k + dk), perm)
            return
        if pruned_by_archive((d + remD, r + remR, k)):   # poda por cota
            stats["pruned"] += 1
            return
        for v in sorted(left, key=lambda x: inst.D[cur][x]):
            dd, dr, dk, nb, _ = inst.advance(cur, b, v)
            left.remove(v)
            perm.append(v)
            dfs(v, nb, d + dd, r + dr, k + dk, perm, left,
                remD - inst.minInD[v], remR - inst.minInR[v])
            perm.pop()
            left.add(v)

    completed = True
    try:
        dfs(0, inst.B, 0.0, 0.0, 0, [], set(inst.dest_ids), remD0, remR0)
    except _Timeout:
        completed = False

    info = {"completed": completed, "nodes": stats["nodes"],
            "pruned": stats["pruned"], "time": time.perf_counter() - t0}
    return sorted(archive, key=lambda s: s[0]), info
