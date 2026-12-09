#!/usr/bin/env python3
"""Correctif idempotent : mission_manager plantait au demarrage dans avoidance.py
(publish_grid : float(self.flight_z) alors que l'altitude de vol n'est pas encore connue,
par exemple quand une carte sauvegardee est rechargee avant le decollage).
On publie alors la grille a z = 0 en attendant."""
import shutil
import sys
from pathlib import Path

MARQUE = "# correctif-flight-z"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/control/avoidance.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Correctif flight_z deja applique, rien a faire.")
    sys.exit(0)
old = "msg.info.origin.position.z = float(self.flight_z)"
new = ("msg.info.origin.position.z = float(self.flight_z if self.flight_z is not None "
       "else 0.0)  " + MARQUE)
n = src.count(old)
if n != 1:
    sys.exit(f"ERREUR : passage trouve {n} fois au lieu de 1, fichier NON modifie. "
             "Envoie-moi : grep -n flight_z " + str(f))
src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_flight_z"))
f.write_text(src, encoding="utf-8")
print(f"Correctif flight_z applique a {f}")
