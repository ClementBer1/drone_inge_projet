"""Découpage d'une zone de fouille entre plusieurs drones (sans ROS : testable seul).

La zone (rectangle xmin, xmax, ymin, ymax) est coupée en bandes égales, parallèles à son
petit côté (bandes les plus « carrées » possible). Les drones sont rangés dans l'ordre de
leur position le long du grand côté et reçoivent les bandes dans le même ordre : chacun
prend la bande la plus proche de lui, sans croiser la route d'un autre.
Les bandes se touchent sans se chevaucher : aucune case n'est fouillée deux fois.
"""


def split_zone(rect, positions):
    """rect : (xmin, xmax, ymin, ymax) ; positions : une (x, y) par drone, ou None si
    inconnue. Retourne une liste de rectangles, dans l'ordre des drones."""
    xmin, xmax, ymin, ymax = rect
    k = len(positions)
    if k == 0:
        return []
    along_x = (xmax - xmin) >= (ymax - ymin)           # on coupe le grand côté
    lo, hi = (xmin, xmax) if along_x else (ymin, ymax)
    center = (lo + hi) / 2.0
    coord = [(p[0] if along_x else p[1]) if p is not None else center for p in positions]
    order = sorted(range(k), key=lambda i: (coord[i], i))
    step = (hi - lo) / k
    out = [None] * k
    for rank, i in enumerate(order):
        a, b = lo + rank * step, lo + (rank + 1) * step
        out[i] = (a, b, ymin, ymax) if along_x else (xmin, xmax, a, b)
    return out
