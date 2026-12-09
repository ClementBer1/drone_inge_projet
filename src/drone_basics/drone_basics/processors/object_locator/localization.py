"""Géométrie de la V4 : d'un cadre 2D dans l'image couleur à une position 3D.

Fonctions pures (sans ROS) pour pouvoir les tester hors simulation.
Repère caméra (camera_link, convention ROS) : x devant, y à gauche, z en haut.
Image : u vers la droite, v vers le bas, en pixels.
"""
import math

import numpy as np


def intrinsics_from_hfov(width, height, hfov):
    """Focale et centre optique (pixels carrés) à partir du champ de vision horizontal."""
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    return fx, fx, width / 2.0, height / 2.0           # fx, fy, cx, cy


def box_to_slopes(u, v, w, h, intr, shrink=0.5):
    """Cadre (centre u, v, taille w, h) -> pentes min/max des rayons qui le traversent.

    Une pente a = (u - cx) / fx vaut "décalage à droite / distance devant".
    On ne garde que le centre du cadre (shrink) pour éviter de prendre le fond.
    """
    fx, fy, cx, cy = intr
    half_w, half_h = shrink * w / 2.0, shrink * h / 2.0
    a_min, a_max = (u - half_w - cx) / fx, (u + half_w - cx) / fx
    b_min, b_max = (v - half_h - cy) / fy, (v + half_h - cy) / fy
    return a_min, a_max, b_min, b_max


def points_in_box(xyz, slopes):
    """Points du nuage (repère caméra) qui tombent dans le cadre vu depuis la caméra."""
    a_min, a_max, b_min, b_max = slopes
    x = xyz[:, 0]
    front = x > 0.1
    xyz, x = xyz[front], x[front]
    a = -xyz[:, 1] / x                                 # y à gauche  -> u à droite
    b = -xyz[:, 2] / x                                 # z en haut   -> v en bas
    keep = (a >= a_min) & (a <= a_max) & (b >= b_min) & (b <= b_max)
    return xyz[keep]


def estimate_position(pts, min_points=5, depth_band=0.8):
    """Position de l'objet : on prend le premier plan (les points les plus proches),
    pour ne pas mélanger l'objet et ce qu'il y a derrière lui."""
    if len(pts) < min_points:
        return None
    d = pts[:, 0]
    front = np.percentile(d, 30)                       # distance du premier plan
    sel = pts[np.abs(d - front) <= depth_band]
    if len(sel) < min_points:
        return None
    return sel.mean(axis=0)


def transform_point(p, translation, q_xyzw):
    """Applique une transformation TF (translation + quaternion x, y, z, w) à un point."""
    x, y, z, w = q_xyzw
    v = np.asarray(p, dtype=float)
    u = np.array([x, y, z])
    # Rotation d'un vecteur par un quaternion : v' = v + 2w(u×v) + 2u×(u×v)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t) + np.asarray(translation, dtype=float)


class ObjectMemory:
    """Liste des objets trouvés : une même personne vue plusieurs fois = un seul objet.

    merge_distance : distance (m) en dessous de laquelle deux vues sont le même objet ;
                     un nombre, ou un dictionnaire par classe {'person': 2.0, 'vehicle': 4.0}.
    """

    def __init__(self, merge_distance=1.5, min_sightings=3, min_weight=0.2):
        self.merge_distance = merge_distance
        self.min_sightings = min_sightings
        # Poids minimal d'une nouvelle vue : une personne qui marche est "suivie" par son
        # objet au lieu de laisser une traînée de doublons derrière elle
        self.min_weight = min_weight
        self.objects = []                              # dicts : id, cls, pos, count
        self.next_id = {}

    def radius(self, cls):
        if isinstance(self.merge_distance, dict):
            return self.merge_distance.get(cls, self.merge_distance.get('default', 1.5))
        return self.merge_distance

    def update(self, cls, pos):
        """Ajoute une observation. Retourne (objet, True si l'objet vient d'être confirmé)."""
        pos = np.asarray(pos, dtype=float)
        best, best_d = None, self.radius(cls)
        for obj in self.objects:
            if obj['cls'] != cls:
                continue
            d = np.linalg.norm(obj['pos'][:2] - pos[:2])   # distance au sol
            if d < best_d:
                best, best_d = obj, d
        if best is None:
            best = {'id': None, 'cls': cls, 'pos': pos, 'count': 0}
            self.objects.append(best)
        # Moyenne glissante : chaque nouvelle vue affine la position.
        # Au début, moyenne simple (poids 1/n) ; ensuite, poids minimal min_weight,
        # pour qu'un objet qui se déplace soit suivi.
        best['count'] += 1
        n = best['count']
        w = max(1.0 / n, self.min_weight)
        best['pos'] = best['pos'] + (pos - best['pos']) * w if n > 1 else pos
        just_confirmed = n == self.min_sightings and best['id'] is None
        if just_confirmed:
            self.next_id[cls] = self.next_id.get(cls, 0) + 1
            best['id'] = self.next_id[cls]
        self.consolidate()
        return best, just_confirmed

    def consolidate(self):
        """Fusionne deux objets de même classe devenus trop proches
        (leurs positions moyennes se sont rapprochées au fil des vues)."""
        merged = True
        while merged:
            merged = False
            for i, a in enumerate(self.objects):
                for b in self.objects[i + 1:]:
                    if a['cls'] != b['cls']:
                        continue
                    if np.linalg.norm(a['pos'][:2] - b['pos'][:2]) >= self.radius(a['cls']):
                        continue
                    keep, drop = (a, b) if a['count'] >= b['count'] else (b, a)
                    n = keep['count'] + drop['count']
                    keep['pos'] = (keep['pos'] * keep['count'] + drop['pos'] * drop['count']) / n
                    keep['count'] = n
                    if keep['id'] is None and drop['id'] is not None:
                        keep['id'] = drop['id']
                    self.objects.remove(drop)
                    merged = True
                    break
                if merged:
                    break

    def confirmed(self):
        return [o for o in self.objects if o['count'] >= self.min_sightings and o['id'] is not None]
