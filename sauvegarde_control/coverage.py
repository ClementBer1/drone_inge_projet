"""Planification de couverture d'une surface de forme et d'orientation quelconques, sans ROS.

Méthode (décomposition boustrophédon) :
  1. on fait tourner le polygone pour que les passages soient horizontaux ;
  2. on trace des lignes parallèles espacées de `spacing` et on calcule les morceaux
     de chaque ligne qui sont à l'intérieur du polygone ;
  3. on regroupe les morceaux en « cellules » : des zones sans creux, balayables
     d'un seul tenant en allers-retours ;
  4. on enchaîne les cellules en allant toujours à la plus proche ;
  5. on essaie plusieurs orientations et on garde le parcours le plus court.

Repère : mètres, x vers l'Est, y vers le Nord, par rapport au point de départ du drone.
"""

import math


# ---------- Outils géométriques ----------

def lane_spacing(altitude, fov, overlap):
    """Écart entre deux passages pour que la caméra (pointée vers le bas) ne rate rien.

    altitude : hauteur de vol (m)
    fov      : champ de vision de la caméra, perpendiculaire au passage (rad)
    overlap  : recouvrement voulu entre deux passages, entre 0 et 1 (0.2 = 20 %)
    """
    footprint = 2.0 * altitude * math.tan(fov / 2.0)   # largeur vue au sol
    return footprint * (1.0 - overlap)


def rotate(points, angle):
    """Fait tourner des points (x, y) d'un angle donné (rad) autour de l'origine."""
    c, s = math.cos(angle), math.sin(angle)
    return [(c * x - s * y, s * x + c * y) for x, y in points]


def polygon_area(polygon):
    """Aire du polygone (formule du lacet), positive ou négative selon le sens."""
    return 0.5 * sum(x1 * y2 - x2 * y1
                     for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]))


def scanline_segments(polygon, y):
    """Morceaux de la droite horizontale d'ordonnée y situés à l'intérieur du polygone.

    On cherche où la droite coupe les côtés, on trie ces points de gauche à droite,
    et on les regroupe par paires : (entrée, sortie), (entrée, sortie)...
    """
    xs = []
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        # Règle « demi-ouverte » : un sommet pile sur la droite n'est compté qu'une fois
        if (y1 <= y < y2) or (y2 <= y < y1):
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    xs.sort()
    return [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]


def overlaps(a, b):
    """Vrai si deux morceaux (x_debut, x_fin) se chevauchent."""
    return max(a[0], b[0]) < min(a[1], b[1])


def strip_segments(polygon, y, half):
    """Morceaux d'un passage, élargis pour couvrir toute la bande [y - half, y + half].

    Sur un bord en biais, la ligne centrale s'arrête trop tôt : un coin de la bande
    resterait invisible pour la caméra. On prolonge donc chaque morceau jusqu'aux
    extrémités de la forme sur toute la hauteur de la bande.
    """
    center = scanline_segments(polygon, y)
    edges = scanline_segments(polygon, y - half) + scanline_segments(polygon, y + half)
    vertices = [x for x, vy in polygon if abs(vy - y) < half]
    widened = []
    for xa, xb in center:
        lo, hi = xa, xb
        for ea, eb in edges:
            if overlaps((ea, eb), (xa, xb)):
                lo, hi = min(lo, ea), max(hi, eb)
        for vx in vertices:
            if lo - half <= vx <= hi + half:   # sommet pointu juste au bout du passage
                lo, hi = min(lo, vx), max(hi, vx)
        widened.append((lo, hi))
    return widened


# ---------- Construction du parcours pour une orientation donnée ----------

def decompose_cells(polygon, spacing, stay_inside=False):
    """Découpe le polygone (déjà tourné) en cellules balayables d'un seul tenant.

    Renvoie une liste de cellules ; chaque cellule est une liste de passages
    (y, x_debut, x_fin), un par ligne, de bas en haut.
    """
    ys = [p[1] for p in polygon]
    y_min, y_max = min(ys), max(ys)
    n_lanes = max(1, math.ceil((y_max - y_min) / spacing))
    step = (y_max - y_min) / n_lanes
    # Passages au milieu de chaque bande : la caméra couvre step/2 de chaque côté
    lanes = [y_min + (i + 0.5) * step for i in range(n_lanes)]

    cells = []        # toutes les cellules
    open_cells = []   # (morceau de la ligne précédente, index de sa cellule)
    for y in lanes:
        if stay_inside:
            segments = scanline_segments(polygon, y)      # passages strictement dans la forme
        else:
            segments = strip_segments(polygon, y, 0.999 * step / 2)   # coins couverts
        new_open = []
        for seg in segments:
            # Morceaux de la ligne précédente qui touchent ce morceau
            touching = [(s, c) for s, c in open_cells if overlaps(s, seg)]
            # Combien de morceaux de la ligne actuelle touchent ce même voisin ?
            if len(touching) == 1:
                prev_seg, cell_idx = touching[0]
                siblings = [s for s in segments if overlaps(s, prev_seg)]
                if len(siblings) == 1:
                    # Continuation simple : même cellule
                    cells[cell_idx].append((y, seg[0], seg[1]))
                    new_open.append((seg, cell_idx))
                    continue
            # Sinon (début, fusion ou séparation de zones) : nouvelle cellule
            cells.append([(y, seg[0], seg[1])])
            new_open.append((seg, len(cells) - 1))
        open_cells = new_open
    return cells


def point_in_polygon(p, polygon):
    """Vrai si le point p est à l'intérieur du polygone (méthode du rayon)."""
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def dist_point_segment(p, a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    norm = dx * dx + dy * dy
    t = 0.0 if norm == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / norm))
    return math.dist(p, (ax + t * dx, ay + t * dy))


def segment_intersection(p1, p2, p3, p4):
    """Point d'intersection des segments [p1 p2] et [p3 p4], ou None."""
    d = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
    if abs(d) < 1e-12:
        return None
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) - (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    u = ((p3[0] - p1[0]) * (p2[1] - p1[1]) - (p3[1] - p1[1]) * (p2[0] - p1[0])) / d
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
    return None


def stays_inside(a, b, polygon, tol):
    """Vrai si le trajet [a b] reste dans le polygone.

    On tolère de franchir le bord à moins de `tol` d'une extrémité : les bouts de
    passages peuvent dépasser légèrement du bord, pour que la caméra voie les coins.
    """
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    for e1, e2 in edges:
        x = segment_intersection(a, b, e1, e2)
        if x is not None and math.dist(x, a) > tol and math.dist(x, b) > tol:
            return False
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    near_edge = min(dist_point_segment(mid, e1, e2) for e1, e2 in edges) < 1e-6
    return near_edge or point_in_polygon(mid, polygon) or math.dist(a, b) <= 2 * tol


def route_inside(a, b, polygon, tol):
    """Chemin le plus court de a à b sans sortir du polygone (graphe de visibilité).

    Si la ligne droite sort de la forme (par exemple pour passer d'une branche
    à l'autre d'un U), on contourne en passant par les sommets du polygone.
    Renvoie les points intermédiaires à ajouter entre a et b.
    """
    if stays_inside(a, b, polygon, tol):
        return []
    nodes = [a, b] + list(polygon)
    n = len(nodes)
    dist = [math.inf] * n
    prev = [None] * n
    dist[0] = 0.0
    todo = set(range(n))
    while todo:                                    # algorithme de Dijkstra
        i = min(todo, key=lambda k: dist[k])
        todo.remove(i)
        if i == 1 or dist[i] == math.inf:
            break
        for j in todo:
            if stays_inside(nodes[i], nodes[j], polygon, tol):
                d = dist[i] + math.dist(nodes[i], nodes[j])
                if d < dist[j]:
                    dist[j], prev[j] = d, i
    if dist[1] == math.inf:
        return []                                  # pas de contournement trouvé : ligne droite
    path, k = [], prev[1]
    while k is not None and k != 0:
        path.append(nodes[k])
        k = prev[k]
    return path[::-1]


def sweep_cell(cell, start):
    """Passages d'une cellule en allers-retours, en partant du coin le plus proche de `start`.

    Renvoie la liste des passages, chacun sous la forme (point_de_début, point_de_fin).
    """
    best = None
    for lanes in (cell, cell[::-1]):                 # de bas en haut, ou de haut en bas
        for first_left in (True, False):             # premier passage vers la droite ou la gauche
            passes = []
            left = first_left
            for y, xa, xb in lanes:
                passes.append(((xa, y), (xb, y)) if left else ((xb, y), (xa, y)))
                left = not left
            d = math.dist(start, passes[0][0])
            if best is None or d < best[0]:
                best = (d, passes)
    return best[1]


def plan_for_angle(polygon, spacing, angle, stay_inside=False):
    """Parcours complet pour une orientation de passages donnée (rad)."""
    rotated = rotate(polygon, -angle)        # passages horizontaux dans ce repère
    cells = decompose_cells(rotated, spacing, stay_inside)

    home = rotate([(0.0, 0.0)], -angle)[0]
    position, path, remaining = home, [], list(cells)
    while remaining:
        # On va toujours balayer la cellule dont le départ est le plus proche
        candidates = [(sweep_cell(c, position), c) for c in remaining]
        passes, chosen = min(candidates, key=lambda pc: math.dist(position, pc[0][0][0]))
        for p_start, p_end in passes:
            if path:
                # Pour rejoindre le passage suivant, on contourne les creux
                # au lieu de les survoler
                path += route_inside(position, p_start, rotated, tol=spacing / 2)
            path += [p_start, p_end]
            position = p_end
        remaining.remove(chosen)

    return rotate(path, angle), len(cells)   # retour dans le repère Est/Nord


def path_length(points):
    """Longueur totale d'un parcours (m), en 2D ou en 3D."""
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


# ---------- Fonction principale ----------

def plan_coverage(polygon, altitude, spacing, sweep_angle=None, stay_inside=False):
    """Waypoints (x, y, z) pour balayer un polygone quelconque.

    polygon     : liste de sommets (x, y) en mètres, dans l'ordre du contour
    sweep_angle : orientation des passages en rad (0 = d'Ouest en Est),
                  ou None pour choisir automatiquement la plus courte
    stay_inside : False -> les bouts de passages peuvent dépasser du bord (jusqu'à
                  un demi-écart) pour que la caméra voie tous les coins ;
                  True  -> le drone reste dans la forme, quitte à rater des coins
    Renvoie (waypoints, infos) ; infos contient l'angle choisi et le nombre de cellules.
    """
    if len(polygon) < 3:
        raise ValueError('Il faut au moins 3 sommets')
    if spacing <= 0:
        raise ValueError('spacing doit être positif')
    if abs(polygon_area(polygon)) < 1e-6:
        raise ValueError('Le polygone a une aire nulle')

    if sweep_angle is None:
        # Candidats : la direction de chaque côté, plus un angle tous les 10°
        angles = {round(math.atan2(y2 - y1, x2 - x1) % math.pi, 6)
                  for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1])}
        angles |= {math.radians(a) for a in range(0, 180, 10)}
    else:
        angles = {sweep_angle}

    best = None
    for angle in angles:
        path, n_cells = plan_for_angle(polygon, spacing, angle, stay_inside)
        full = [(0.0, 0.0)] + path + [(0.0, 0.0)]       # départ et retour au point de départ
        length = path_length(full)
        if best is None or length < best[0]:
            best = (length, angle, path, n_cells)

    length, angle, path, n_cells = best
    waypoints = [(0.0, 0.0, altitude)]                  # monter à la verticale du départ
    waypoints += [(x, y, altitude) for x, y in path]
    waypoints.append((0.0, 0.0, altitude))              # revenir au-dessus du départ

    # On retire les points identiques qui se suivent
    cleaned = [waypoints[0]]
    for wp in waypoints[1:]:
        if math.dist(wp, cleaned[-1]) > 1e-3:
            cleaned.append(wp)

    infos = {'angle_deg': math.degrees(angle) % 180, 'cells': n_cells,
             'length': path_length(cleaned)}
    return cleaned, infos
