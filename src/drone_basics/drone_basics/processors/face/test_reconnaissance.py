"""Test SANS ROS de la reconnaissance faciale sur la webcam (q pour quitter)."""
import sys
import time

import cv2

from faces import UNKNOWN, FaceDatabase, FaceDetector, FaceRecognizer

detector, recognizer, base = FaceDetector(), FaceRecognizer(), FaceDatabase()
if not base.people:
    sys.exit('Personne n\'est enregistré : lancer d\'abord  python3 enregistrer_visage.py NOM')
print('Personnes connues :', ', '.join(base.people))

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
t0, n = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    faces = detector.detect(frame)
    labels = []
    for f in faces:
        name, score = base.identify(recognizer.embedding(frame, f)[0])
        labels.append(f'{name} {score:.2f}')
    out = detector.draw(frame, faces, labels)
    for f, lab in zip(faces, labels):          # inconnu en rouge
        if lab.startswith(UNKNOWN):
            x, y, w, h = (int(v) for v in f['box'])
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    n += 1
    cv2.putText(out, f'{n / (time.time() - t0):.0f} img/s', (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow('Reconnaissance (q pour quitter)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
