"""Enregistre le visage d'une personne VOLONTAIRE, avec la webcam (sans ROS).

    python3 enregistrer_visage.py Clement

Le programme prend 20 photos sous différents angles, en te guidant à l'écran.
Elles sont rangées dans ~/drone_inge_projet/visages/Clement/
Pour effacer : rm -r ~/drone_inge_projet/visages/Clement
"""
import sys
import time

import cv2
import numpy as np

from faces import FaceDatabase, FaceDetector, FaceRecognizer

if len(sys.argv) != 2:
    sys.exit('Utilisation : python3 enregistrer_visage.py NOM   (sans espace ni accent)')
name = sys.argv[1]
print(f'Enregistrement de « {name} ».')
print('Rappel : uniquement une personne qui a donné son accord. Les données restent sur ce PC.')

ETAPES = ['Regarde la camera', 'Tourne un peu la tete a GAUCHE', 'Tourne un peu la tete a DROITE',
          'Leve un peu le menton', 'Baisse un peu le menton']
PAR_ETAPE = 4
detector, recognizer, base = FaceDetector(), FaceRecognizer(), FaceDatabase()

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():
    sys.exit('Webcam introuvable : vérifier avec  ls /dev/video*')
embs, crops, last = [], [], 0.0
total = len(ETAPES) * PAR_ETAPE
while len(embs) < total:
    ok, frame = cap.read()
    if not ok:
        break
    faces = detector.detect(frame)
    etape = ETAPES[len(embs) // PAR_ETAPE]
    out = detector.draw(frame, faces)
    if len(faces) == 1 and faces[0]['score'] > 0.9 and time.time() - last > 0.5:
        emb, crop = recognizer.embedding(frame, faces[0])
        embs.append(emb)
        crops.append(crop)
        last = time.time()
    msg = etape if len(faces) == 1 else ('Une seule personne devant la camera !' if faces
                                         else 'Aucun visage : approche-toi')
    cv2.putText(out, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.rectangle(out, (10, 45), (10 + int(300 * len(embs) / total), 60), (0, 255, 0), -1)
    cv2.rectangle(out, (10, 45), (310, 60), (255, 255, 255), 1)
    cv2.imshow('Enregistrement (q pour annuler)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        sys.exit('Annulé : rien n\'a été enregistré.')
cap.release()
cv2.destroyAllWindows()

# On écarte les photos ratées (flou, autre personne passée devant) :
# celles qui ressemblent peu à la moyenne des autres
embs = np.array(embs)
moyenne = embs.mean(axis=0)
moyenne /= np.linalg.norm(moyenne)
garder = embs @ moyenne > 0.5
n = base.add(name, embs[garder], [c for c, g in zip(crops, garder) if g])
print(f'{int(garder.sum())} photos gardées sur {len(embs)}. « {name} » a maintenant {n} empreintes.')
print(f'Personnes connues : {", ".join(base.people)}')
