# ==============================================================================
# Autor: Àngel Lahuerta Romero
# Asignatura: Diseño Avanzado de Algoritmos
# Universitat: UniPRO
# ==============================================================================
"""
core.py
-------
Núcleo compartido por los tres enfoques: geometría 2D, grafo de visibilidad,
modelo de la instancia (pesos vectoriales, batería, recargas), utilidades de
Pareto/métricas y gráficas. Cada sección tiene su propio comentario descriptivo.
"""

import heapq
import json
import math

import matplotlib
matplotlib.use("Agg")                      # sin ventana: guarda PNG
import matplotlib.pyplot as plt

# ============================================================================
# common/geometry.py
# ------------------
# Primitivas de geometría computacional 2D (Tema 7 / material de geometría).
#
# Se usan para dos cosas en el proyecto:
#   1. Decidir si un tramo de vuelo (segmento) cruza una zona no-fly (polígono).
#   2. Calcular el riesgo de un tramo respecto a zonas sensibles (distancia
#      punto-segmento).
#
# Todas las funciones trabajan con puntos como tuplas (x, y) y son O(1) salvo las
# que recorren los lados de un polígono (O(m), con m = nº de lados).
# ============================================================================
EPS = 1e-9  # tolerancia numérica para comparaciones en coma flotante


# ------------------------------------------------------------------ orientación
def cross(o, a, b):
    """Producto vectorial (a-o) x (b-o). >0: giro antihorario, <0: horario."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def orient(o, a, b):
    """Signo del giro o->a->b: +1 antihorario, -1 horario, 0 colineales."""
    c = cross(o, a, b)
    if abs(c) < EPS:
        return 0
    return 1 if c > 0 else -1


def on_segment(a, b, q):
    """¿Un punto q colineal con ab cae dentro de la caja del segmento ab?"""
    return (min(a[0], b[0]) - EPS <= q[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= q[1] <= max(a[1], b[1]) + EPS)


# ------------------------------------------------------------ intersecciones
def segments_intersect(p1, p2, p3, p4):
    """
    Intersección de segmentos (incluye casos límite/colineales).
    Dos segmentos se cortan si cada uno "cubre" la recta del otro (los
    extremos caen a lados opuestos) o si un extremo cae sobre el otro segmento.
    """
    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, p2, p3):
        return True
    if o2 == 0 and on_segment(p1, p2, p4):
        return True
    if o3 == 0 and on_segment(p3, p4, p1):
        return True
    if o4 == 0 and on_segment(p3, p4, p2):
        return True
    return False


def segments_properly_intersect(p1, p2, p3, p4):
    """
    Intersección PROPIA: se cruzan en un punto interior de ambos segmentos.
    Un simple roce en un extremo no cuenta. Es la que usamos contra los lados
    de las zonas no-fly para permitir vuelos que bordean un polígono.
    """
    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


# ------------------------------------------------------------------ distancias
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist_point_segment(q, a, b):
    """
    Distancia mínima de q al segmento ab: se proyecta q sobre la recta con el
    producto escalar y se recorta el parámetro t al intervalo [0, 1].
    """
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < EPS:
        return dist(q, a)
    t = ((q[0] - a[0]) * vx + (q[1] - a[1]) * vy) / l2
    t = max(0.0, min(1.0, t))
    return dist(q, (a[0] + t * vx, a[1] + t * vy))


# ------------------------------------------------------------------- polígonos
def polygon_signed_area(poly):
    """Teorema de los cordones (shoelace). >0 antihorario, <0 horario."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def point_on_boundary(q, poly):
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if orient(a, b, q) == 0 and on_segment(a, b, q):
            return True
    return False


def point_in_polygon(q, poly):
    """
    Inclusión de punto por trazado de rayo horizontal hacia la derecha:
    nº de cruces impar => dentro. Los puntos del borde se consideran dentro.
    """
    if point_on_boundary(q, poly):
        return True
    x, y = q
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > y) != (b[1] > y):  # el lado cruza la altura y del rayo
            x_cut = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < x_cut:
                inside = not inside
    return inside


def point_strictly_inside(q, poly):
    """Dentro del polígono y NO sobre su borde."""
    return point_in_polygon(q, poly) and not point_on_boundary(q, poly)


def segment_blocked_by_polygon(p, q, poly):
    """
    ¿El tramo pq atraviesa el interior del polígono (zona no-fly)?
      - cruza propiamente algún lado, o
      - alguno de sus puntos de muestra (extremos, 1/4, 1/2, 3/4) queda
        estrictamente dentro (cubre cuerdas entre dos vértices del polígono).
    Rozar un vértice o ir por el borde NO bloquea.
    """
    n = len(poly)
    for i in range(n):
        if segments_properly_intersect(p, q, poly[i], poly[(i + 1) % n]):
            return True
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        pt = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        if point_strictly_inside(pt, poly):
            return True
    return False


# ============================================================================
# common/visibility.py
# --------------------
# Grafo de visibilidad para planificar vuelos entre puntos evitando zonas no-fly.
#
# Idea (geometría computacional clásica):
#   * Los nodos son los puntos clave (hub, destinos, estaciones) más las ESQUINAS
#     de los polígonos no-fly, ligeramente "infladas" hacia fuera para que el dron
#     pueda bordearlas sin tocarlas.
#   * Dos nodos están conectados si el segmento que los une no atraviesa ningún
#     polígono (test de intersección de segmentos de common/geometry.py).
#   * El camino más corto entre dos puntos clave en este grafo es siempre factible
#     (nunca entra en una zona no-fly) y es óptimo en distancia euclídea.
#
# Complejidad de construcción: O(V^2 * P * m) tests de segmento (V nodos,
# P polígonos, m lados), suficiente para las instancias del enunciado (N<=25).
# ============================================================================
def inflate_polygon(poly, eps=1.0):
    """
    Desplaza cada vértice 'eps' unidades alejándolo del centroide.
    Válido para polígonos convexos (los que genera el proyecto).
    """
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, y in poly:
        d = dist((x, y), (cx, cy)) or 1.0
        out.append((x + (x - cx) / d * eps, y + (y - cy) / d * eps))
    return out


def build_waypoints(polys, eps=1.0):
    """Esquinas infladas de todos los polígonos que no caen dentro de otro."""
    wps = []
    for i, poly in enumerate(polys):
        for v in inflate_polygon(poly, eps):
            if not any(point_in_polygon(v, other) for other in polys):
                wps.append(v)
    return wps


def is_visible(p, q, polys):
    """Visibilidad directa: el segmento pq no cruza ninguna zona no-fly."""
    return not any(segment_blocked_by_polygon(p, q, poly) for poly in polys)


def build_visibility_graph(points, polys):
    """
    Devuelve la lista de adyacencia {i: [(j, distancia), ...]} sobre 'points'.
    Se prueba cada par una sola vez y se añade la arista en ambos sentidos.
    """
    n = len(points)
    adj = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if is_visible(points[i], points[j], polys):
                d = dist(points[i], points[j])
                adj[i].append((j, d))
                adj[j].append((i, d))
    return adj


def dijkstra(adj, src):
    """Dijkstra con cola de prioridad (heap): O(E log V). Devuelve (dist, prev)."""
    distv = {src: 0.0}
    prev = {}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > distv.get(u, float("inf")):
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < distv.get(v, float("inf")):
                distv[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return distv, prev


def reconstruct(prev, src, dst):
    """Reconstruye la lista de nodos del camino src -> dst desde 'prev'."""
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1]


# ============================================================================
# common/instance.py
# ------------------
# Modelado formal del problema (optimización combinatoria multiobjetivo).
#
# Nodos clave (índices):  0 = hub | 1..n = destinos | n+1..n+s = estaciones de carga
#
# Cada par de nodos clave (u, v) tiene un peso VECTORIAL
#         w(u, v) = < distancia, riesgo, consumo de batería >
# calculado sobre el camino más corto del grafo de visibilidad (evita no-fly).
#
# Solución = permutación de los n destinos (circuito hamiltoniano hub->...->hub).
# Las recargas NO se codifican: las inserta de forma determinista el decodificador
# (`advance`) cuando la batería no permite llegar al siguiente punto con margen.
#
# Objetivos (todos a MINIMIZAR):
#     f1 = distancia total        f2 = riesgo acumulado        f3 = nº de recargas
# ============================================================================
def edge_vector(p, q, risk_zones, rate):
    """
    Peso vectorial de un tramo recto pq:
      distancia = longitud euclídea
      riesgo    = sum_z peso_z * longitud * max(0, 1 - d(centro_z, pq)/radio_z)
                  (más riesgo cuanto más cerca de una zona sensible pasa el tramo;
                   d = distancia punto-segmento)
      consumo   = distancia * tasa de consumo
    """
    length = dist(p, q)
    risk = 0.0
    for z in risk_zones:
        d = dist_point_segment(z["center"], p, q)
        risk += z["weight"] * length * max(0.0, 1.0 - d / z["radius"])
    return length, risk, length * rate


class Instance:
    def __init__(self, data):
        self.name = data.get("name", "instancia")
        self.data = data
        hub = tuple(data["hub"])
        dests = [tuple(p) for p in data["destinations"]]
        stations = [tuple(p) for p in data["stations"]]
        self.polys = [[tuple(v) for v in poly] for poly in data["no_fly"]]
        self.risk_zones = data["risk_zones"]
        self.rate = data.get("battery_rate", 1.0)

        self.n = len(dests)
        self.pts = [hub] + dests + stations          # coordenadas de nodos clave
        self.K = len(self.pts)
        self.dest_ids = list(range(1, self.n + 1))
        self.station_ids = list(range(self.n + 1, self.K))

        self._build_matrices()
        self._build_battery_model()
        self._build_bounds_and_scales()

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            return Instance(json.load(f))

    # ------------------------------------------------------------ preproceso
    def _build_matrices(self):
        """
        1) Grafo de visibilidad sobre (puntos clave + esquinas no-fly).
        2) Dijkstra desde cada punto clave => camino más corto factible.
        3) Se agregan los vectores (dist, riesgo, consumo) a lo largo del camino.
        Resultado: matrices D, R, C (KxK) y los caminos para dibujar.
        """
        wps = build_waypoints(self.polys)
        allp = self.pts + wps
        adj = build_visibility_graph(allp, self.polys)
        self.D = [[0.0] * self.K for _ in range(self.K)]
        self.R = [[0.0] * self.K for _ in range(self.K)]
        self.C = [[0.0] * self.K for _ in range(self.K)]
        self._paths = {}
        for u in range(self.K):
            _, prev = dijkstra(adj, u)
            for v in range(self.K):
                if u == v:
                    continue
                path = reconstruct(prev, u, v)
                d = r = c = 0.0
                for a, b in zip(path, path[1:]):
                    ed, er, ec = edge_vector(allp[a], allp[b],
                                             self.risk_zones, self.rate)
                    d, r, c = d + ed, r + er, c + ec
                self.D[u][v], self.R[u][v], self.C[u][v] = d, r, c
                self._paths[(u, v)] = [allp[i] for i in path]

    def leg_coords(self, u, v):
        """Coordenadas del tramo u->v (incluye esquinas de rodeo)."""
        return self._paths[(u, v)]

    def _build_battery_model(self):
        """
        Capacidad B = 2 * (mayor consumo entre dos nodos clave). Así se garantiza
        que cualquier ruta decodificada es factible (ver `advance`).
        reserve[v] = consumo mínimo desde v hasta alguna estación: margen de
        seguridad que se exige al llegar a v para poder seguir volando.
        """
        self.B = self.data.get("battery_capacity") or \
            2.0 * max(max(row) for row in self.C)
        self.reserve = [0.0] * self.K
        for v in range(self.K):
            if self.station_ids:
                self.reserve[v] = min((self.C[v][s] for s in self.station_ids
                                       if s != v), default=0.0)
        self.reserve[0] = 0.0   # al hub solo se exige llegar (ahí se termina)

    def _build_bounds_and_scales(self):
        """
        - minIn_*[w]: coste mínimo de entrar a w desde cualquier otro nodo clave.
          Es una cota inferior válida para la poda de ramificación y poda.
        - scales: factores de normalización (a partir de un vecino más cercano)
          para escalarizar objetivos de distinta magnitud.
        """
        dn = [0] + self.dest_ids
        self.minInD = {w: min(self.D[u][w] for u in range(self.K) if u != w)
                       for w in dn}
        self.minInR = {w: min(self.R[u][w] for u in range(self.K) if u != w)
                       for w in dn}
        perm = self._nn_perm()
        d, r, k = self.evaluate(perm)
        self.scales = (max(d, 1.0), max(r, 1.0), 3.0)

    def _nn_perm(self):
        left, cur, perm = set(self.dest_ids), 0, []
        while left:
            nxt = min(left, key=lambda v: self.D[cur][v])
            perm.append(nxt)
            left.remove(nxt)
            cur = nxt
        return perm

    # ------------------------------------------------------- decodificador
    def advance(self, cur, b, v):
        """
        Mueve el dron de 'cur' (batería b) al nodo v (destino o hub=0).

        Regla de recarga:
          * Vuelo directo si al llegar queda batería >= reserve[v].
          * Si no, se desvía por la estación s que minimiza dist(cur,s)+dist(s,v)
            entre las alcanzables con la batería actual; ahí se recarga al 100%.
        Devuelve (dist, riesgo, nº_recargas, batería_final, estación_o_None).
        Con B = 2*max(C) siempre existe estación alcanzable y el resultado es
        factible (la batería al llegar a cualquier nodo cubre su 'reserve').
        """
        if self.C[cur][v] <= b - self.reserve[v] + 1e-9:
            return (self.D[cur][v], self.R[cur][v], 0,
                    b - self.C[cur][v], None)
        best, best_cost = None, math.inf
        for s in self.station_ids:
            if s != cur and self.C[cur][s] <= b + 1e-9:
                cost = self.D[cur][s] + self.D[s][v]
                if cost < best_cost:
                    best, best_cost = s, cost
        if best is None:  # no debería ocurrir; salvaguarda
            best = self.station_ids[0]
        s = best
        return (self.D[cur][s] + self.D[s][v], self.R[cur][s] + self.R[s][v],
                1, self.B - self.C[s][v], s)

    def evaluate(self, perm, with_route=False):
        """
        Evalúa una permutación de destinos: O(n * |estaciones|).
        Devuelve el vector (distancia, riesgo, recargas) y, opcionalmente, la
        ruta completa como lista de nodos clave (con estaciones intercaladas).
        """
        cur, b, d, r, k = 0, self.B, 0.0, 0.0, 0
        route = [0]
        for v in list(perm) + [0]:
            dd, dr, dk, b, via = self.advance(cur, b, v)
            d, r, k = d + dd, r + dr, k + dk
            if via is not None:
                route.append(via)
            route.append(v)
            cur = v
        vec = (d, r, k)
        return (vec, route) if with_route else vec

    def scalar(self, vec, w):
        """Escalarización ponderada normalizada (T9: fórmula ponderada)."""
        return sum(w[i] * vec[i] / self.scales[i] for i in range(3))


# ============================================================================
# common/pareto.py
# ----------------
# Herramientas de optimización multiobjetivo (todos los objetivos se MINIMIZAN).
#
#   * dominancia y filtrado de soluciones no dominadas
#   * fast non-dominated sorting y crowding distance (NSGA-II)
#   * hipervolumen (HSO por rebanadas) y diversidad de la frontera
#
# Una "solución" del proyecto es la tupla (vec, perm): vec = vector de objetivos,
# perm = permutación de destinos que lo produce.
# ============================================================================
TOL = 1e-9


def dominates(a, b):
    """a domina a b: no es peor en ningún objetivo y es mejor en al menos uno."""
    better = False
    for x, y in zip(a, b):
        if x > y + TOL:
            return False
        if x < y - TOL:
            better = True
    return better


def weakly_dominates(a, b):
    """a es <= b en todos los objetivos (incluye el caso de vectores iguales)."""
    return all(x <= y + TOL for x, y in zip(a, b))


def nondominated(solutions):
    """Filtra una lista de (vec, perm) y deja solo la frontera, sin duplicados."""
    out = []
    for vec, perm in sorted(solutions, key=lambda s: s[0]):
        if not any(weakly_dominates(o[0], vec) for o in out):
            out = [o for o in out if not dominates(vec, o[0])]
            out.append((vec, perm))
    return out


# ------------------------------------------------------------------ NSGA-II
def fast_non_dominated_sort(vecs):
    """
    Algoritmo de Deb et al.: para cada p se guarda S_p (a quién domina) y
    n_p (cuántos lo dominan). Los de n_p = 0 forman F0; al "retirarlos" se
    decrementa n_q de sus dominados y los que llegan a 0 forman el frente
    siguiente. Complejidad O(M N^2). Devuelve lista de frentes (índices).
    """
    n = len(vecs)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(vecs[p], vecs[q]):
                S[p].append(q)
            elif dominates(vecs[q], vecs[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(vecs, front):
    """
    Distancia de amontonamiento: suma, por objetivo, de la distancia normalizada
    entre vecinos. Los extremos reciben infinito (se conservan siempre).
    """
    dist = {i: 0.0 for i in front}
    m = len(vecs[0])
    for k in range(m):
        order = sorted(front, key=lambda i: vecs[i][k])
        lo, hi = vecs[order[0]][k], vecs[order[-1]][k]
        dist[order[0]] = dist[order[-1]] = math.inf
        if hi - lo < TOL:
            continue
        for a in range(1, len(order) - 1):
            dist[order[a]] += (vecs[order[a + 1]][k] - vecs[order[a - 1]][k]) / (hi - lo)
    return dist


# --------------------------------------------------- métricas de calidad
def normalize_fronts(fronts, margin=1.1):
    """
    Normaliza varias fronteras con un mismo ideal/nadir (calculados sobre la
    unión) para que las métricas sean comparables entre algoritmos.
    Devuelve (fronteras normalizadas, punto de referencia).
    """
    allv = [v for f in fronts for v in f]
    m = len(allv[0])
    lo = [min(v[k] for v in allv) for k in range(m)]
    hi = [max(v[k] for v in allv) for k in range(m)]
    span = [(hi[k] - lo[k]) or 1.0 for k in range(m)]
    norm = [[tuple((v[k] - lo[k]) / span[k] for k in range(m)) for v in f]
            for f in fronts]
    return norm, tuple([margin] * m)


def _nd_vecs(points):
    out = []
    for p in sorted(set(points)):
        if not any(weakly_dominates(o, p) for o in out):
            out = [o for o in out if not dominates(p, o)]
            out.append(p)
    return out


def hypervolume(points, ref):
    """
    Hipervolumen dominado respecto a 'ref' (minimización), por rebanadas (HSO):
    se ordena por el último objetivo y se suma, para cada franja, el volumen
    (m-1)-dimensional de los puntos que la cubren. Válido para m pequeño.
    """
    pts = [tuple(p) for p in points if all(p[k] < ref[k] for k in range(len(ref)))]
    return _hv(_nd_vecs(pts), tuple(ref))


def _hv(pts, ref):
    if not pts:
        return 0.0
    if len(ref) == 1:
        return ref[0] - min(p[0] for p in pts)
    pts = sorted(pts, key=lambda p: p[-1])
    vol = 0.0
    for i, p in enumerate(pts):
        upper = pts[i + 1][-1] if i + 1 < len(pts) else ref[-1]
        depth = upper - p[-1]
        if depth > 0:
            sub = _nd_vecs([q[:-1] for q in pts[:i + 1]])
            vol += depth * _hv(sub, ref[:-1])
    return vol


def diversity(points):
    """Distancia euclídea media entre todos los pares de soluciones."""
    n = len(points)
    if n < 2:
        return 0.0
    s, c = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s += math.dist(points[i], points[j])
            c += 1
    return s / c


# ============================================================================
# common/plotting.py
# ------------------
# Gráfica de fronteras de Pareto (matplotlib, backend sin ventana para que funcione en
# cualquier entorno; los PNG se guardan en la carpeta indicada).
# ============================================================================
def plot_fronts(fronts_by_algo, path, title=""):
    """Proyección distancia-riesgo de las fronteras (tamaño = nº de recargas)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"exact_bb": "o", "geo_heuristic": "s", "metaheuristic": "^"}
    for name, front in fronts_by_algo.items():
        if not front:
            continue
        ax.scatter([v[0] for v, _ in front], [v[1] for v, _ in front],
                   s=[30 + 25 * v[2] for v, _ in front], alpha=0.65,
                   marker=markers.get(name, "o"), label=name)
    ax.set_xlabel("Distancia total")
    ax.set_ylabel("Riesgo acumulado")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
