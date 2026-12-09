#!/usr/bin/env python3
"""Correctif idempotent : navigation pratique sur la carte du poste de pilotage.
  - molette (ou deux doigts sur le pave tactile) : zoom centre sur le curseur
  - clic du milieu glisse, ou Maj + clic gauche glisse : deplacer la carte
  - bouton « Vue d'ensemble » : revient au cadrage automatique
  - case « Suivre le drone » : la carte reste centree sur le drone, au zoom choisi
Le cadrage choisi est garde entre deux rafraichissements de la carte."""
import shutil
import sys
from pathlib import Path

MARQUE = "# correctif-vue"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Correctif du zoom deja applique, rien a faire.")
    sys.exit(0)

METHODES = '''    # ---- navigation sur la carte  # correctif-vue
    def apply_view(self):
        ax = self.map.ax
        if self.follow_box.isChecked() and self.data.pose is not None:
            x, y = self.data.pose[0], self.data.pose[1]
            (x0, x1), (y0, y1) = self._view or (ax.get_xlim(), ax.get_ylim())
            hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
            self._view = ((x - hw, x + hw), (y - hh, y + hh))
        if self._view is not None:
            ax.set_xlim(*self._view[0])
            ax.set_ylim(*self._view[1])

    def reset_view(self):
        self._view = None
        self.follow_box.setChecked(False)
        ax = self.map.ax
        ax.set_autoscale_on(True)
        self.draw_overlays()
        ax.autoscale_view()
        self.canvas.draw_idle()

    def on_scroll(self, ev):
        if ev.inaxes is not self.map.ax or ev.xdata is None:
            return
        ax = self.map.ax
        k = 0.8 if ev.button == 'up' else 1.25
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        x, y = ev.xdata, ev.ydata
        self._view = ((x + (x0 - x) * k, x + (x1 - x) * k), (y + (y0 - y) * k, y + (y1 - y) * k))
        self.apply_view()
        self.canvas.draw_idle()

    def on_pan_press(self, ev):
        shift = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier)
        if ev.inaxes is self.map.ax and (ev.button == 2 or (ev.button == 1 and shift)):
            ax = self.map.ax
            self._pan = (ev.x, ev.y, ax.get_xlim(), ax.get_ylim())

    def on_pan_move(self, ev):
        if self._pan is None or ev.x is None:
            return
        px, py, (x0, x1), (y0, y1) = self._pan
        bb = self.map.ax.bbox
        dx = (ev.x - px) * (x1 - x0) / max(bb.width, 1)
        dy = (ev.y - py) * (y1 - y0) / max(bb.height, 1)
        self.follow_box.setChecked(False)
        self._view = ((x0 - dx, x1 - dx), (y0 - dy, y1 - dy))
        self.apply_view()
        self.canvas.draw_idle()

    def on_pan_release(self, ev):
        self._pan = None

'''

REMPLACEMENTS = [
    # connexions des evenements
    ("        self.canvas.mpl_connect('button_press_event', self.on_map_click)\n",
     "        self._view, self._pan = None, None  # correctif-vue\n"
     "        self.canvas.mpl_connect('button_press_event', self.on_map_click)\n"
     "        self.canvas.mpl_connect('scroll_event', self.on_scroll)  # correctif-vue\n"
     "        self.canvas.mpl_connect('button_press_event', self.on_pan_press)  # correctif-vue\n"
     "        self.canvas.mpl_connect('motion_notify_event', self.on_pan_move)  # correctif-vue\n"
     "        self.canvas.mpl_connect('button_release_event', self.on_pan_release)  # correctif-vue\n"),
    # boutons
    ("        tools.addWidget(self.legend_box)\n",
     "        tools.addWidget(self.legend_box)\n"
     "        _b = QtWidgets.QPushButton('Vue d\\'ensemble')  # correctif-vue\n"
     "        _b.clicked.connect(self.reset_view)  # correctif-vue\n"
     "        tools.addWidget(_b)  # correctif-vue\n"
     "        self.follow_box = QtWidgets.QCheckBox('Suivre le drone')  # correctif-vue\n"
     "        self.follow_box.toggled.connect(lambda on: (self.apply_view(), self.canvas.draw_idle()))  # correctif-vue\n"
     "        tools.addWidget(self.follow_box)  # correctif-vue\n"),
    # Maj + clic = deplacement, pas un ordre
    ("        x, y = ev.xdata, ev.ydata\n",
     "        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier:  # correctif-vue\n"
     "            return\n"
     "        x, y = ev.xdata, ev.ydata\n"),
    # garder le cadrage choisi apres chaque rafraichissement
    ("            ax.set_facecolor('white')\n",
     "            ax.set_facecolor('white')\n"
     "        self.apply_view()  # correctif-vue\n"),
    # nouvelles methodes
    ("    # ================= Commandes =================\n",
     METHODES + "    # ================= Commandes =================\n"),
]
manquants = [i + 1 for i, (old, _) in enumerate(REMPLACEMENTS) if src.count(old) != 1]
if manquants:
    sys.exit(f"ERREUR : passage(s) {manquants} introuvable(s) ou en double, fichier NON modifie.")
for old, new in REMPLACEMENTS:
    src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_zoom"))
f.write_text(src, encoding="utf-8")
print(f"Correctif du zoom applique a {f}")
