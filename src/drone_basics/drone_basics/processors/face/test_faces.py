"""Test SANS ROS : détection de visages sur la webcam (ou sur une image).

    python3 test_faces.py              -> webcam n°0, fenêtre en direct (q pour quitter)
    python3 test_faces.py photo.jpg    -> une image, résultat dans photo_visages.jpg
"""
import sys
import time

import cv2

from faces import FaceDetector

detector = FaceDetector()

if len(sys.argv) > 1:
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f'Image illisible : {sys.argv[1]}')
    faces = detector.detect(img)
    print(f'{len(faces)} visage(s) :', [f"score {f['score']:.2f}" for f in faces])
    out = sys.argv[1].rsplit('.', 1)[0] + '_visages.jpg'
    cv2.imwrite(out, detector.draw(img, faces))
    print(f'Résultat : {out}')
    sys.exit(0)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():
    sys.exit('Webcam introuvable : vérifier avec  ls /dev/video*')
t0, n = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    faces = detector.detect(frame)
    n += 1
    fps = n / (time.time() - t0)
    out = detector.draw(frame, faces)
    cv2.putText(out, f'{fps:.0f} img/s - {len(faces)} visage(s)', (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow('Test visages (q pour quitter)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
