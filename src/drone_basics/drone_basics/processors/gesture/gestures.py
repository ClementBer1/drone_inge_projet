"""Reconnaissance de gestes de la main (MediaPipe), sans ROS.

Utilisé par le nœud gesture_node et par le test test_gestes.py.

Deux étages :
  1. MediaPipe trouve les mains, leurs 21 points (articulations, bout des doigts)
     et reconnaît 7 gestes de base : poing, main ouverte, index levé, pouce levé,
     pouce baissé, V de la victoire, "I love you" (pouce + index + auriculaire) ;
  2. NOTRE code transforme un geste en ORDRE pour le drone, seulement s'il est tenu
     un moment (on ne décolle pas sur un geste aperçu une fraction de seconde),
     et ajoute la direction pointée par l'index.

Les 21 points (numéros MediaPipe) : 0 poignet ; pouce 1-4 ; index 5-8 ;
majeur 9-12 ; annulaire 13-16 ; auriculaire 17-20 (le dernier de chaque doigt = le bout).
"""
import math
import os

import cv2
import numpy as np

DEFAULT_MODEL = os.path.expanduser('~/drone_inge_projet/models/gesture_recognizer.task')

# Geste MediaPipe -> ordre pour le drone (modifiable à volonté)
COMMANDS = {
    'Open_Palm': 'stop',            # main ouverte face au drone : vol stationnaire
    'Closed_Fist': 'suis_moi',      # poing fermé : suivre la personne
    'Thumb_Up': 'decolle',          # pouce levé
    'Thumb_Down': 'atterris',       # pouce baissé
    'Victory': 'photo',             # V : prendre une photo
    'ILoveYou': 'retour_maison',    # pouce + index + auriculaire
    'Pointing_Up': 'pointe',        # index tendu : la direction est calculée à part
}
NAMES_FR = {'Open_Palm': 'main ouverte', 'Closed_Fist': 'poing', 'Thumb_Up': 'pouce leve',
            'Thumb_Down': 'pouce baisse', 'Victory': 'V', 'ILoveYou': 'I love you',
            'Pointing_Up': 'index', 'None': '-'}
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


def pointing_direction(landmarks):
    """Direction de l'index (de sa base, point 5, à son bout, point 8), dans l'image.
    Retourne 'haut', 'bas', 'gauche' ou 'droite', vus par la personne qui pointe
    (l'image de la caméra est en miroir par rapport à elle), et l'angle en degrés."""
    base, tip = np.asarray(landmarks[5]), np.asarray(landmarks[8])
    dx, dy = tip[0] - base[0], tip[1] - base[1]       # y de l'image vers le bas
    angle = math.degrees(math.atan2(-dy, dx))           # 0 = droite de l'image, 90 = haut
    if -45 <= angle < 45:
        return 'gauche', angle      # droite de l'image = gauche de la personne
    if 45 <= angle < 135:
        return 'haut', angle
    if angle >= 135 or angle < -135:
        return 'droite', angle
    return 'bas', angle


class GestureReader:
    """Enveloppe autour du GestureRecognizer de MediaPipe, en mode vidéo."""

    def __init__(self, model=DEFAULT_MODEL, num_hands=2, min_confidence=0.5):
        if not os.path.exists(model):
            raise FileNotFoundError(f'Modèle introuvable : {model}')
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence)
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        self.last_ms = -1

    def read(self, bgr, t_ms):
        """Image BGR + date (ms, croissante) -> liste de mains :
        {'gesture', 'score', 'side', 'landmarks' (21 points en pixels), 'direction'}"""
        t_ms = max(int(t_ms), self.last_ms + 1)          # MediaPipe exige des dates croissantes
        self.last_ms = t_ms
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.recognizer.recognize_for_video(image, t_ms)
        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms])
            g = result.gestures[i][0] if result.gestures and result.gestures[i] else None
            side = result.handedness[i][0].category_name if result.handedness else '?'
            name = g.category_name if g else 'None'
            hand = {'gesture': name, 'score': g.score if g else 0.0, 'side': side,
                    'landmarks': pts, 'direction': None}
            if name == 'Pointing_Up' or self.index_only(pts):
                hand['gesture'] = 'Pointing_Up'
                hand['direction'] = pointing_direction(pts)[0]
            hands.append(hand)
        return hands

    @staticmethod
    def index_only(pts):
        """Index tendu, autres doigts pliés (quelle que soit la direction) : MediaPipe ne
        reconnaît que l'index vers le HAUT, on détecte nous-mêmes les autres directions."""
        wrist = pts[0]
        def extended(tip, pip):          # le bout est plus loin du poignet que l'articulation
            return np.linalg.norm(pts[tip] - wrist) > 1.15 * np.linalg.norm(pts[pip] - wrist)
        return (extended(8, 6) and not extended(12, 10) and not extended(16, 14)
                and not extended(20, 18))

    @staticmethod
    def draw(bgr, hands, command=None):
        out = bgr.copy()
        for hand in hands:
            pts = hand['landmarks'].astype(int)
            for a, b in HAND_LINKS:
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2)
            for p in pts:
                cv2.circle(out, tuple(p), 3, (0, 128, 255), -1)
            text = NAMES_FR.get(hand['gesture'], hand['gesture'])
            if hand['direction']:
                text += f' -> {hand["direction"]}'
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(out, f'{text} {hand["score"]:.2f}', (int(x), max(20, int(y) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 255), 2)
        if command:
            cv2.putText(out, f'ORDRE : {command}', (10, out.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        return out


class GestureFilter:
    """Transforme les gestes vus image par image en ORDRES fiables.

    Un ordre n'est donné que si le même geste est vu pendant `hold` secondes
    (avec au moins `min_score`), puis on attend `cooldown` secondes avant le suivant :
    un geste à moitié fait ou une main qui passe ne déclenchent rien.
    """

    def __init__(self, hold=0.7, cooldown=2.0, min_score=0.6):
        self.hold, self.cooldown, self.min_score = hold, cooldown, min_score
        self.current, self.since, self.last_command_t = None, None, -1e9

    def update(self, t, hands):
        """t en secondes. Retourne un ordre (str) au moment où il est validé, sinon None."""
        best = max(hands, key=lambda h: h['score'], default=None)
        key = None
        if best and best['score'] >= self.min_score and best['gesture'] in COMMANDS:
            key = COMMANDS[best['gesture']]
            if key == 'pointe':
                key = f'va_{best["direction"]}' if best['direction'] else None
        if key != self.current:                       # nouveau geste : on (re)démarre le chrono
            self.current, self.since = key, t
            return None
        if key is None or t - self.since < self.hold or t - self.last_command_t < self.cooldown:
            return None
        self.last_command_t = t
        self.since = t + 1e9                           # un seul ordre par geste tenu
        return key

    def progress(self, t):
        """Avancement (0 à 1) du geste en cours, pour l'afficher."""
        if self.current is None or self.since is None or self.since > t:
            return 0.0
        return min(1.0, (t - self.since) / self.hold)
