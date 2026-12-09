"""Suivi visuel d'un objet QUELCONQUE désigné par un clic (sans ROS, testable seul).

YOLO ne connaît que 80 catégories. Ici, on suit n'importe quoi : une boîte, une tache
au sol, un ballon... Il suffit de l'encadrer une fois dans l'image.

Principe :
  1. au clic, on mémorise l'apparence de l'objet (le contenu du cadre) ;
  2. à chaque image, le traqueur CSRT d'OpenCV cherche où ce contenu s'est déplacé
     (il compare couleurs et contours, et s'adapte quand l'objet change un peu) ;
  3. s'il le perd (objet caché, sorti du champ), on cherche le modèle mémorisé :
       - si on connaît la position 3D de la cible (target_memory), SEULEMENT dans une
         fenêtre autour de l'endroit où elle devrait apparaître, avec un modèle mis à
         l'échelle de la distance (plus loin = plus petit) ;
       - si elle est derrière la caméra ou hors champ : on ne cherche pas du tout ;
       - si on ne connaît pas encore sa position 3D : dans toute l'image (ancien comportement).
On travaille sur une image réduite de moitié : 4 fois moins de calcul.
"""
import cv2
import numpy as np

NONE, TRACKING, LOST = 'aucune', 'suivie', 'perdue'
SKIP = 'hors_champ'                              # consigne de recherche : ne pas chercher


def default_box(u, v, size=80):
    """Cadre carré centré sur un simple clic (u, v)."""
    return (int(u - size / 2), int(v - size / 2), int(size), int(size))


class ClickTracker:
    def __init__(self, scale=0.5, redetect_threshold=0.65, redetect_every=5):
        self.scale = scale
        self.threshold = redetect_threshold      # ressemblance minimale pour "retrouvé"
        self.redetect_every = redetect_every     # on ne cherche pas à chaque image (coûteux)
        self.reset()

    def reset(self):
        self.state = NONE
        self.box = None                          # (x, y, largeur, hauteur) en pleine résolution
        self.tracker = None
        self.template = None
        self.template_depth = None               # distance (m) de la cible quand le modèle a été pris
        self.lost_frames = 0
        self.score = 0.0
        self.search_box = None                   # dernière fenêtre de recherche (pleine résolution)

    def _small(self, bgr):
        return cv2.resize(bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def _start(self, small, box_small):
        params = cv2.TrackerCSRT_Params()
        self.tracker = cv2.TrackerCSRT.create(params)
        self.tracker.init(small, tuple(int(v) for v in box_small))

    def select(self, bgr, box):
        """Désigne la cible : box = (x, y, largeur, hauteur) en pixels de l'image complète."""
        h, w = bgr.shape[:2]
        x, y, bw, bh = box
        x, y = max(0, min(int(x), w - 8)), max(0, min(int(y), h - 8))
        bw, bh = max(8, min(int(bw), w - x)), max(8, min(int(bh), h - y))
        small = self._small(bgr)
        s = self.scale
        box_small = (x * s, y * s, max(4, bw * s), max(4, bh * s))
        self._start(small, box_small)
        bx, by, bbw, bbh = (int(v) for v in box_small)
        self.template = cv2.cvtColor(small[by:by + bbh, bx:bx + bbw], cv2.COLOR_BGR2GRAY)
        self.template_depth = None
        self.search_box = None
        self.box, self.state, self.lost_frames, self.score = (x, y, bw, bh), TRACKING, 0, 1.0

    def update(self, bgr, search=None):
        """Nouvelle image -> état ('aucune', 'suivie', 'perdue') et cadre (ou None).

        search (utilisé seulement quand la cible est perdue) :
          None              : chercher dans toute l'image ;
          SKIP              : ne pas chercher (cible hors champ ou derrière la caméra) ;
          (u, v, r, k)      : chercher autour du pixel (u, v) de l'image complète, à moins
                              de r pixels, avec le modèle mis à l'échelle k.
        """
        if self.state == NONE:
            return self.state, None
        small = self._small(bgr)
        s = self.scale
        if self.state == TRACKING:
            ok, b = self.tracker.update(small)
            h, w = small.shape[:2]
            inside = ok and b[2] > 2 and b[3] > 2 and b[0] + b[2] > 0 and b[1] + b[3] > 0 \
                and b[0] < w and b[1] < h
            if inside:
                self.box = tuple(int(v / s) for v in b)
                return self.state, self.box
            self.state, self.lost_frames = LOST, 0
        # PERDUE : on cherche le modèle mémorisé, de temps en temps
        self.lost_frames += 1
        self.search_box = None
        if search == SKIP or self.template is None or self.lost_frames % self.redetect_every:
            return self.state, None
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        tpl = self.template
        x0 = y0 = 0
        if search is not None:
            u, v, r, k = search
            k = float(np.clip(k, 0.4, 2.5))
            if abs(k - 1.0) > 0.05:
                tw0, th0 = tpl.shape[1], tpl.shape[0]
                tpl = cv2.resize(tpl, (max(4, int(round(tw0 * k))), max(4, int(round(th0 * k)))),
                                 interpolation=cv2.INTER_LINEAR)
            th, tw = tpl.shape
            cu, cv_, rs = u * s, v * s, r * s
            H, W = gray.shape
            x0 = int(max(0, cu - rs - tw / 2))
            y0 = int(max(0, cv_ - rs - th / 2))
            x1 = int(min(W, cu + rs + tw / 2))
            y1 = int(min(H, cv_ + rs + th / 2))
            if x1 <= x0 or y1 <= y0:
                return self.state, None
            gray = gray[y0:y1, x0:x1]
            self.search_box = (int(x0 / s), int(y0 / s), int((x1 - x0) / s), int((y1 - y0) / s))
        th, tw = tpl.shape
        if gray.shape[0] > th and gray.shape[1] > tw:
            res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(res)
            self.score = float(best)
            if best >= self.threshold:
                lx, ly = loc[0] + x0, loc[1] + y0
                self._start(small, (lx, ly, tw, th))
                self.box = (int(lx / s), int(ly / s), int(tw / s), int(th / s))
                self.state = TRACKING
                return self.state, self.box
        return self.state, None
