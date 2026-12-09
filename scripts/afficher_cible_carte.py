#!/usr/bin/env python3
"""Correctif idempotent : la cible cliquée dans la vue FPV apparaît sur la carte du poste
de pilotage (croix magenta « cible »), à sa position mémorisée par target_tracker
(topic /target/position). Elle disparaît quand la cible est annulée (touche C)."""
import shutil
import sys
from pathlib import Path

MARQUE = "# cible-carte"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Affichage de la cible deja en place, rien a faire.")
    sys.exit(0)
REMPLACEMENTS = [
    ("from geometry_msgs.msg import PoseStamped\n",
     "from geometry_msgs.msg import PointStamped, PoseStamped  # cible-carte\n"),
    ("        self.poi_pub = tele.create_publisher(Path, 'mission/pois', latched)\n",
     "        self.poi_pub = tele.create_publisher(Path, 'mission/pois', latched)\n"
     "        self.clicked_target = None  # cible-carte\n"
     "        tele.create_subscription(PointStamped, '/target/position', self.on_clicked_target,  # cible-carte\n"
     "                                 latched)\n"),
    ("        self.dest, = ax.plot([], [], '*', color='#2ca02c', ms=22, mec='black', zorder=8)\n",
     "        self.dest, = ax.plot([], [], '*', color='#2ca02c', ms=22, mec='black', zorder=8)\n"
     "        self.ct_mark, = ax.plot([], [], 'X', color='magenta', mec='black', ms=16, zorder=9,  # cible-carte\n"
     "                                label='cible cliquée')\n"
     "        self.ct_txt = ax.annotate('', (0, 0), xytext=(9, -15), textcoords='offset points',  # cible-carte\n"
     "                                  color='magenta', weight='bold', fontsize=9, zorder=9)\n"),
    ("        # Points d'intérêt cliqués\n",
     "        ct = self.clicked_target  # cible-carte\n"
     "        if ct is not None:\n"
     "            self.ct_mark.set_data([ct[0]], [ct[1]])\n"
     "            self.ct_txt.xy = ct\n"
     "            self.ct_txt.set_text('cible')\n"
     "        else:\n"
     "            self.ct_mark.set_data([], [])\n"
     "            self.ct_txt.set_text('')\n"
     "        # Points d'intérêt cliqués\n"),
    ("    def publish_pois(self):\n",
     "    def on_clicked_target(self, msg):  # cible-carte\n"
     "        self.clicked_target = (msg.point.x, msg.point.y) if msg.header.frame_id else None\n"
     "\n"
     "    def publish_pois(self):\n"),
]
manquants = [i + 1 for i, (old, _) in enumerate(REMPLACEMENTS) if src.count(old) != 1]
if manquants:
    sys.exit(f"ERREUR : passage(s) {manquants} introuvable(s) ou en double, fichier NON modifie.")
for old, new in REMPLACEMENTS:
    src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_cible"))
f.write_text(src, encoding="utf-8")
print(f"Affichage de la cible ajoute a {f}")
