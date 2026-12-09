"""Test SANS ROS des gestes sur la webcam (q pour quitter).

Gestes reconnus -> ordre (après 0,7 s de geste tenu) :
  main ouverte = stop          poing = suis_moi          pouce levé = decolle
  pouce baissé = atterris      V = photo                 I love you = retour_maison
  index tendu  = va_haut / va_bas / va_gauche / va_droite
"""
import sys
import time

import cv2

from gestures import GestureFilter, GestureReader

reader, filt = GestureReader(), GestureFilter()
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():
    sys.exit('Webcam introuvable : vérifier avec  ls /dev/video*')
t0, n, last_cmd, last_cmd_t = time.time(), 0, None, 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.time()
    hands = reader.read(frame, (t - t0) * 1000)
    cmd = filt.update(t, hands)
    if cmd:
        print(f'>>> ORDRE : {cmd}')
        last_cmd, last_cmd_t = cmd, t
    out = reader.draw(frame, hands, last_cmd if t - last_cmd_t < 2.0 else None)
    # Barre d'avancement : combien de temps encore tenir le geste
    w = int(200 * filt.progress(t))
    cv2.rectangle(out, (10, 40), (10 + w, 52), (0, 128, 255), -1)
    cv2.rectangle(out, (10, 40), (210, 52), (255, 255, 255), 1)
    n += 1
    cv2.putText(out, f'{n / (t - t0):.0f} img/s', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2)
    cv2.imshow('Gestes (q pour quitter)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
