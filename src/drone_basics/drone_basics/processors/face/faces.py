"""Détection de visages avec YuNet (réseau de neurones intégré à OpenCV).

Sans ROS : utilisé par le nœud face_detector et par le test test_faces.py.

Pour chaque visage, YuNet donne :
  - un cadre (x, y, largeur, hauteur) en pixels ;
  - 5 points caractéristiques : œil droit, œil gauche, nez, coin droit et gauche de la bouche ;
  - un score de confiance entre 0 et 1.
Les 5 points serviront à la reconnaissance faciale : ils permettent de "redresser" le visage.
"""
import os

import cv2
import numpy as np

DEFAULT_MODEL = os.path.expanduser(
    '~/drone_inge_projet/models/face_detection_yunet_2023mar.onnx')
LANDMARK_COLORS = [(255, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 255)]  # BGR


class FaceDetector:
    def __init__(self, model=DEFAULT_MODEL, score_threshold=0.8, max_width=640):
        if not os.path.exists(model):
            raise FileNotFoundError(f'Modèle introuvable : {model}')
        self.max_width = max_width
        self.size = (320, 320)
        # nms 0.3 : deux cadres qui se recouvrent à plus de 30 % = un seul visage
        self.net = cv2.FaceDetectorYN.create(model, '', self.size, score_threshold, 0.3, 50)

    def detect(self, bgr):
        """Image BGR -> liste de visages {'box', 'landmarks', 'score', 'raw'}."""
        h, w = bgr.shape[:2]
        # Le réseau travaille sur une image réduite (plus rapide), on remet à l'échelle après
        scale = min(1.0, self.max_width / w)
        small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
        size = (small.shape[1], small.shape[0])
        if size != self.size:
            self.net.setInputSize(size)
            self.size = size
        _, rows = self.net.detect(small)
        faces = []
        if rows is None:
            return faces
        for r in rows:
            r = r.copy()
            r[:14] /= scale                     # cadre (4) + 5 points (10) : retour à l'échelle
            faces.append({
                'box': tuple(float(v) for v in r[0:4]),
                'landmarks': r[4:14].reshape(5, 2),
                'score': float(r[14]),
                'raw': r,                        # ligne complète, utile à la reconnaissance
            })
        return faces

    @staticmethod
    def draw(bgr, faces, labels=None):
        """Dessine cadres, points et scores sur une copie de l'image."""
        out = bgr.copy()
        for i, f in enumerate(faces):
            x, y, w, h = (int(v) for v in f['box'])
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            for (px, py), color in zip(f['landmarks'], LANDMARK_COLORS):
                cv2.circle(out, (int(px), int(py)), 3, color, -1)
            text = labels[i] if labels else f'visage {f["score"]:.2f}'
            cv2.putText(out, text, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)
        return out


# =====================================================================
#  Reconnaissance faciale (SFace) : QUI est ce visage ?
# =====================================================================
#
# Principe :
#   1. grâce aux 5 points de YuNet, on "redresse" le visage : yeux à l'horizontale,
#      toujours au même endroit, image de 112 x 112 pixels ;
#   2. le réseau SFace transforme ce visage en une "empreinte" : 128 nombres ;
#   3. deux photos de la même personne donnent des empreintes proches,
#      deux personnes différentes des empreintes éloignées.
# On compare les empreintes par la "similarité cosinus" : 1 = identiques, 0 = sans rapport.
# OpenCV recommande de considérer que c'est la même personne au-dessus de 0,363.
#
# Vie privée : n'enregistrer que des personnes qui ont donné leur accord.
# Les empreintes restent sur ce PC, dans ~/drone_inge_projet/visages/<nom>/.
# Pour effacer une personne : rm -r ~/drone_inge_projet/visages/<nom>

SFACE_MODEL = os.path.expanduser('~/drone_inge_projet/models/face_recognition_sface_2021dec.onnx')
DATABASE_DIR = os.path.expanduser('~/drone_inge_projet/visages')
COSINE_THRESHOLD = 0.363
UNKNOWN = 'inconnu'


class FaceRecognizer:
    def __init__(self, model=SFACE_MODEL):
        if not os.path.exists(model):
            raise FileNotFoundError(f'Modèle introuvable : {model}')
        self.net = cv2.FaceRecognizerSF.create(model, '')

    def embedding(self, bgr, face):
        """Empreinte (128 nombres, norme 1) d'un visage détecté par FaceDetector,
        et l'image redressée de 112 x 112 pixels."""
        crop = self.net.alignCrop(bgr, face['raw'])
        feat = self.net.feature(crop).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9), crop


class FaceDatabase:
    """Les personnes connues : un dossier par personne, avec ses empreintes."""

    def __init__(self, folder=DATABASE_DIR, threshold=COSINE_THRESHOLD):
        self.folder = folder
        self.threshold = threshold
        self.people = {}            # nom -> tableau (N, 128) d'empreintes
        self.stamp = None
        self.load()

    def load(self):
        self.people = {}
        if os.path.isdir(self.folder):
            for name in sorted(os.listdir(self.folder)):
                f = os.path.join(self.folder, name, 'empreintes.npy')
                if os.path.isfile(f):
                    self.people[name] = np.load(f)
        self.stamp = self.signature()
        return self.people

    def signature(self):
        """Change dès qu'une personne est ajoutée ou supprimée (pour recharger à chaud)."""
        if not os.path.isdir(self.folder):
            return None
        return tuple(sorted((n, os.path.getmtime(os.path.join(self.folder, n)))
                            for n in os.listdir(self.folder)))

    def reload_if_changed(self):
        if self.signature() != self.stamp:
            self.load()
            return True
        return False

    def identify(self, emb):
        """Empreinte -> (nom, similarité). Le nom est 'inconnu' sous le seuil."""
        best, best_score = UNKNOWN, 0.0
        for name, embs in self.people.items():
            score = float(np.max(embs @ emb))       # on garde la photo la plus ressemblante
            if score > best_score:
                best, best_score = name, score
        if best_score < self.threshold:
            return UNKNOWN, best_score
        return best, best_score

    def add(self, name, embs, crops=()):
        """Enregistre (ou complète) une personne."""
        d = os.path.join(self.folder, name)
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, 'empreintes.npy')
        embs = np.asarray(embs, dtype=np.float32)
        if os.path.isfile(f):
            embs = np.vstack([np.load(f), embs])
        np.save(f, embs)
        start = len([x for x in os.listdir(d) if x.endswith('.jpg')])
        for i, crop in enumerate(crops):
            cv2.imwrite(os.path.join(d, f'visage_{start + i:03d}.jpg'), crop)
        self.load()
        return len(embs)
