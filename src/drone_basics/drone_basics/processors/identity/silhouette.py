"""Signature d'une silhouette : reconnaître une personne à ses VÊTEMENTS (sans ROS).

Le visage n'est visible que de face et de près. La silhouette, elle, se voit de dos,
de loin, de côté. On la résume par les couleurs de deux zones du corps :
    - le HAUT (torse : de 20 % à 50 % de la hauteur du cadre) ;
    - le BAS  (jambes : de 55 % à 90 %).
Pour chaque zone, un histogramme teinte x saturation (espace HSV : la teinte change peu
avec l'éclairage, contrairement au rouge-vert-bleu). On ne garde que la moitié centrale
en largeur, pour éviter le décor sur les côtés du cadre.

Deux signatures se comparent par l'"intersection" des histogrammes : 1 = mêmes couleurs,
0 = rien en commun. C'est volontairement simple et explicable ; on pourra plus tard ajouter
l'empreinte d'un réseau de neurones de "ré-identification" (OSNet...).
"""
import cv2
import numpy as np

H_BINS, S_BINS = 12, 4                       # 12 teintes x 4 niveaux de saturation
ZONES = {'haut': (0.20, 0.50), 'bas': (0.55, 0.90)}


def zone_histogram(hsv, mask=None):
    h = cv2.calcHist([hsv], [0, 1], mask, [H_BINS, S_BINS], [0, 180, 0, 256]).flatten()
    # Les couleurs très sombres ou très claires (noir, blanc, gris) ont une teinte instable :
    # on les compte à part, par luminosité
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    grey = s < 40
    extra = np.array([np.sum(grey & (v < 70)), np.sum(grey & (v >= 70) & (v < 180)),
                      np.sum(grey & (v >= 180))], dtype=np.float32)
    h = np.concatenate([h, extra])
    return h / max(h.sum(), 1e-6)


def signature(bgr, box):
    """Image BGR + cadre (x, y, largeur, hauteur) -> signature (vecteur), ou None si trop petit."""
    x, y, w, h = (int(round(v)) for v in box)
    H, W = bgr.shape[:2]
    x0, x1 = max(0, x + w // 4), min(W, x + 3 * w // 4)   # moitié centrale en largeur
    if h < 40 or x1 - x0 < 6:
        return None
    parts = []
    for top, bottom in ZONES.values():
        y0, y1 = max(0, y + int(top * h)), min(H, y + int(bottom * h))
        if y1 - y0 < 4:
            return None
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        parts.append(zone_histogram(hsv))
    return np.concatenate(parts).astype(np.float32)


def similarity(a, b):
    """Ressemblance de deux signatures, de 0 à 1 (moyenne haut / bas)."""
    n = len(a) // 2
    inter = lambda p, q: float(np.minimum(p, q).sum())
    return 0.5 * (inter(a[:n], b[:n]) + inter(a[n:], b[n:]))
