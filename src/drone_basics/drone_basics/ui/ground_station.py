"""Poste de pilotage (Qt) : choisir la mission du drone et la changer EN VOL.

Fenêtre :
  - à gauche : la CARTE (obstacles, trajectoires, personnes, points d'intérêt) avec le
    BROUILLARD DE GUERRE : noir = jamais vu, gris = déjà vu, blanc = vu en ce moment ;
      clic gauche       : aller à ce point (même dans une zone inexplorée)
      Ctrl + clic       : ajouter un point d'intérêt
      clic droit        : retirer le point d'intérêt le plus proche
  - à droite, en haut : la VUE FPV (clic = désigner une cible, clic droit = « va là »)
  - à droite, au milieu : le MENU DES MISSIONS et leurs réglages, les boutons
      Lancer | Stationnaire | Retour à la base | ATTERRISSAGE D'URGENCE
  - à droite, en bas : onglets Vol (paramètres), Personnes (liste + journal), Points d'intérêt.

Les ordres partent vers mission_manager (control/mission_manager.py).
    ros2 launch drone_basics pilotage.launch.py
"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import json
import math
import threading
import time

import cv2
import matplotlib

matplotlib.use('QtAgg')
import numpy as np
import rclpy
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from nav_msgs.msg import Path
from geometry_msgs.msg import PointStamped, PoseStamped  # cible-carte
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from drone_basics.common.drone_files import drone_name
from drone_basics.ui.dashboard import Telemetry
from drone_basics.ui.fpv_view import FpvView
from drone_basics.ui.mission_map import MissionData, MissionMap

FACES_DIR = os.path.expanduser('~/drone_inge_projet/visages')

# (clé, titre, réglages) ; réglage = (nom, libellé, type, défaut, options)
MISSIONS = [
    ('goto', 'Aller à un point', [
        ('x', 'x Est (m) — clic sur la carte', 'float', 10.0, (-200, 200)),
        ('y', 'y Nord (m)', 'float', 0.0, (-200, 200)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('patrol', 'Patrouille point(s) d\'intérêt', [
        ('radius', 'Rayon de l\'orbite (m)', 'float', 8.0, (3, 50)),
        ('turns', 'Tours par point (0 = sans fin)', 'float', 1.0, (0, 20)),
        ('speed', 'Vitesse (m/s)', 'float', 2.0, (0.5, 6)),
        ('direction', 'Sens', 'choice', 'horaire', ['horaire', 'anti-horaire']),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('perimeter', 'Patrouille périmètre auto', [
        ('margin', 'Marge autour des points (m)', 'float', 8.0, (3, 50)),
        ('turns', 'Tours (0 = sans fin)', 'float', 0.0, (0, 20)),
        ('speed', 'Vitesse (m/s)', 'float', 2.5, (0.5, 6)),
        ('direction', 'Sens', 'choice', 'horaire', ['horaire', 'anti-horaire']),
        ('camera', 'Caméra', 'choice', 'avant', ['avant', 'interieur']),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('search', 'Fouille autonome', [
        ('size', 'Demi-côté de la zone (m)', 'float', 30.0, (10, 80)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('find', 'Trouve et suis', [
        ('who', 'Qui ? (nom, Pxxx, * = n\'importe qui)', 'people', '*', None),
        ('distance', 'Distance de suivi (m)', 'float', 6.0, (3, 20)),
        ('size', 'Zone de recherche, demi-côté (m)', 'float', 30.0, (10, 80)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('inspect', 'Inspecte', [
        ('target', 'Objet connu', 'objects', '', None),
        ('radius', 'Rayon (m, 0 = auto)', 'float', 0.0, (0, 30)),
        ('alt_low', 'Altitude basse (m)', 'float', 2.5, (1.5, 30)),
        ('alt_high', 'Altitude haute (m)', 'float', 6.0, (1.5, 30)),
        ('speed', 'Vitesse (m/s)', 'float', 1.5, (0.5, 4))]),
    ('home', 'Retour à la base', [
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('land', 'Atterrissage d\'urgence', []),
]


def set_default_altitude(altitude):
    """Altitude proposée par défaut dans toutes les missions (décalée par drone en essaim)."""
    for i, (key, title, params) in enumerate(MISSIONS):
        MISSIONS[i] = (key, title, [(n, l, t, altitude if n == 'altitude' else d, o)
                                    for n, l, t, d, o in params])


class FpvLabel(QtWidgets.QLabel):
    """Image FPV ; transmet les clics en pixels de l'image d'origine."""

    def __init__(self, fpv):
        super().__init__('en attente de la caméra...')
        self.fpv = fpv
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setStyleSheet('background: #111; color: #bbb;')
        self.img_size = None          # (largeur, hauteur) de l'image d'origine
        self.shown = None             # (x0, y0, largeur, hauteur) de l'image dans le label

    def show_image(self, bgr):
        h, w = bgr.shape[:2]
        self.img_size = (w, h)
        lw, lh = self.width(), self.height()
        s = min(lw / w, lh / h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        q = QtGui.QImage(rgb.data, nw, nh, 3 * nw, QtGui.QImage.Format_RGB888).copy()
        self.setPixmap(QtGui.QPixmap.fromImage(q))
        self.shown = ((lw - nw) // 2, (lh - nh) // 2, nw, nh)

    def to_image(self, ev):
        if self.shown is None:
            return None
        x0, y0, nw, nh = self.shown
        w, h = self.img_size
        u = (ev.x() - x0) * w / nw
        v = (ev.y() - y0) * h / nh
        return min(max(u, 0), w - 1), min(max(v, 0), h - 1)

    def mousePressEvent(self, ev):
        p = self.to_image(ev)
        if p is None:
            return
        if ev.button() == QtCore.Qt.LeftButton:
            self.fpv.drag_start = self.fpv.drag_now = p
        elif ev.button() == QtCore.Qt.RightButton:
            self.fpv.goto_pixel(*p)

    def mouseMoveEvent(self, ev):
        p = self.to_image(ev)
        if p is not None and self.fpv.drag_start is not None:
            self.fpv.drag_now = p

    def mouseReleaseEvent(self, ev):
        p = self.to_image(ev)
        if ev.button() == QtCore.Qt.LeftButton and self.fpv.drag_start is not None:
            self.fpv.end_drag(*(p or self.fpv.drag_now))


class GroundStation(QtWidgets.QMainWindow):
    def __init__(self, data, fpv, tele):
        super().__init__()
        self.data, self.fpv, self.tele = data, fpv, tele
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.req_pub = tele.create_publisher(String, 'mission/request', 10)
        self.poi_pub = tele.create_publisher(Path, 'mission/pois', latched)
        self.clicked_target = None  # cible-carte
        tele.create_subscription(PointStamped, 'target/position', self.on_clicked_target,  # cible-carte
                                 latched)
        self.pois = []
        self.flying = False
        name = drone_name(tele)                       # 'px4_1'... en essaim, '' sinon
        self.setWindowTitle(f'Poste de pilotage du drone {name}'.strip())
        self.resize(1700, 980)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.setCentralWidget(split)
        split.addWidget(self.build_map())
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.fpv_label = FpvLabel(fpv)
        right.addWidget(self.fpv_label)
        right.addWidget(self.build_controls())
        right.addWidget(self.build_tabs())
        right.setSizes([380, 330, 300])
        split.addWidget(right)
        split.setSizes([900, 800])
        QtWidgets.QShortcut(QtGui.QKeySequence('C'), self, activated=fpv.cancel_target)

        self._fog_key = None  # allegement
        self._prof = {'update_fpv': [0, 0.0, 0], 'update_slow': [0, 0.0, 0]}  # allegement
        for _n in self._prof:  # allegement
            setattr(self, _n, self._timed(_n, getattr(self, _n)))  # allegement
        self.t_prof = QtCore.QTimer(self, timeout=self.report_prof)  # allegement
        self.t_prof.start(10000)  # allegement
        QtCore.QTimer.singleShot(3000, self.freeze_layout)  # allegement
        self.t_fpv = QtCore.QTimer(self, timeout=self.update_fpv)
        self.t_fpv.start(100)                               # vue FPV : 10 images/s
        self.t_map = QtCore.QTimer(self, timeout=self.update_slow)
        self.t_map.start(1000)  # allegement : 1 fois/s
        pass                               # carte et panneaux : 2 fois/s

    def _timed(self, name, fn):  # allegement
        def wrapper():
            t0 = time.perf_counter()
            fn()
            p = self._prof[name]
            p[0] += 1
            p[1] += time.perf_counter() - t0
        return wrapper

    def report_prof(self):  # allegement
        txt = []
        for name, p in self._prof.items():
            n, t = p[0], p[1]
            txt.append(f'{name}: {n / 10:.1f}/s, {1000 * t / max(n, 1):.0f} ms par appel')
            p[0], p[1] = 0, 0.0
        txt.append(f'images FPV neuves: {getattr(self, "_fpv_new", 0) / 10:.1f}/s')  # perf-fpv
        self._fpv_new = 0
        self.tele.get_logger().info('MESURE station | ' + ' | '.join(txt))

    def freeze_layout(self):  # allegement
        try:
            self.canvas.draw()
            self.fig.set_layout_engine('none')
            self.tele.get_logger().info('Mise en page de la carte figee')
        except Exception as e:
            self.tele.get_logger().warn(f'freeze_layout impossible : {e}')

    # ================= Carte =================
    def build_map(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(2, 2, 2, 2)
        self.fig = Figure(figsize=(9, 9), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        ax = self.fig.add_subplot(111)
        self.map = MissionMap(self.data, ax=ax, interactive=False)
        self.map.help.set_visible(False)
        self.map.seen_img.set_visible(False)
        self.map.seen_img.set_alpha(0)                      # remplacé par le brouillard
        # Brouillard de guerre : une image RGBA par-dessus le fond, sous les tracés
        # (sous les obstacles : on les voit toujours, et au-dessus du fond)
        self.fog = ax.imshow(np.zeros((1, 1, 4)), origin='lower', zorder=-2,
                             interpolation='nearest', extent=(0, 1, 0, 1))
        self.fog.set_visible(False)
        self.cone = Polygon(np.zeros((3, 2)), closed=True, fc='white', ec='none', alpha=1.0,
                            zorder=-1.5)
        ax.add_patch(self.cone)
        self.poi_pts, = ax.plot([], [], 'D', color='gold', mec='black', ms=11, zorder=8,
                                label='point d\'intérêt')
        self.poi_txt, self.id_txt = [], []
        self.dest, = ax.plot([], [], '*', color='#2ca02c', ms=22, mec='black', zorder=8)
        self.ct_mark, = ax.plot([], [], 'X', color='magenta', mec='black', ms=16, zorder=9,  # cible-carte
                                label='cible cliquée')
        self.ct_txt = ax.annotate('', (0, 0), xytext=(9, -15), textcoords='offset points',  # cible-carte
                                  color='magenta', weight='bold', fontsize=9, zorder=9)
        self._view, self._pan = None, None  # correctif-vue
        self.canvas.mpl_connect('button_press_event', self.on_map_click)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)  # correctif-vue
        self.canvas.mpl_connect('button_press_event', self.on_pan_press)  # correctif-vue
        self.canvas.mpl_connect('motion_notify_event', self.on_pan_move)  # correctif-vue
        self.canvas.mpl_connect('button_release_event', self.on_pan_release)  # correctif-vue
        tools = QtWidgets.QHBoxLayout()
        tools.addWidget(NavigationToolbar2QT(self.canvas, w))
        self.fog_box = QtWidgets.QCheckBox('Brouillard de guerre')
        self.fog_box.setChecked(True)
        tools.addWidget(self.fog_box)
        self.legend_box = QtWidgets.QCheckBox('Légende')
        self.legend_box.setChecked(False)
        self.legend_box.toggled.connect(lambda on: (ax.get_legend().set_visible(on),
                                                    self.canvas.draw_idle()))
        ax.get_legend().set_visible(False)
        tools.addWidget(self.legend_box)
        _b = QtWidgets.QPushButton('Vue d\'ensemble')  # correctif-vue
        _b.clicked.connect(self.reset_view)  # correctif-vue
        tools.addWidget(_b)  # correctif-vue
        self.follow_box = QtWidgets.QCheckBox('Suivre le drone')  # correctif-vue
        self.follow_box.toggled.connect(lambda on: (self.apply_view(), self.canvas.draw_idle()))  # correctif-vue
        tools.addWidget(self.follow_box)  # correctif-vue
        lay.addLayout(tools)
        lay.addWidget(self.canvas)
        hint = QtWidgets.QLabel('clic : aller ici   |   Ctrl+clic : point d\'intérêt   |   '
                                'clic droit : retirer un point d\'intérêt')
        hint.setStyleSheet('color: #555;')
        lay.addWidget(hint)
        return w

    def on_map_click(self, ev):
        tb = self.canvas.toolbar
        if ev.inaxes is not self.map.ax or ev.xdata is None or (tb is not None and tb.mode):
            return
        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier:  # correctif-vue
            return
        x, y = ev.xdata, ev.ydata
        ctrl = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ControlModifier) \
            or (ev.key is not None and 'control' in ev.key)  # correctif-ctrl
        if ev.button == 1 and ctrl:
            self.pois.append((x, y))
            self.publish_pois()
            self.draw_overlays()  # correctif-ctrl : affichage immediat
            self.log_status(f'Point d\'intérêt POI{len(self.pois)} ajouté')  # correctif-ctrl
        elif ev.button == 3 and self.pois:
            d = [math.dist(p, (x, y)) for p in self.pois]
            if min(d) < 5.0:
                self.pois.pop(int(np.argmin(d)))
                self.publish_pois()
        elif ev.button == 1:
            self.select_mission('goto')
            self.fields['goto']['x'].setValue(x)
            self.fields['goto']['y'].setValue(y)
            self.dest.set_data([x], [y])
            if self.flying:                          # en vol : on y va tout de suite
                self.launch()
            else:
                self.log_status(f'Destination ({x:.0f}, {y:.0f}) : appuie sur Lancer')
        self.canvas.draw_idle()

    def on_clicked_target(self, msg):  # cible-carte
        self.clicked_target = (msg.point.x, msg.point.y) if msg.header.frame_id else None

    def publish_pois(self):
        msg = Path()
        msg.header.frame_id = 'odom'
        for x, y in self.pois:
            p = PoseStamped()
            p.pose.position.x, p.pose.position.y = float(x), float(y)
            p.pose.orientation.w = 1.0
            msg.poses.append(p)
        self.poi_pub.publish(msg)
        self.refresh_poi_list()

    def draw_overlays(self):
        ax = self.map.ax
        ct = self.clicked_target  # cible-carte
        if ct is not None:
            self.ct_mark.set_data([ct[0]], [ct[1]])
            self.ct_txt.xy = ct
            self.ct_txt.set_text('cible')
        else:
            self.ct_mark.set_data([], [])
            self.ct_txt.set_text('')
        # Points d'intérêt cliqués
        for t in self.poi_txt + self.id_txt:
            t.remove()
        self.poi_txt, self.id_txt = [], []
        if self.pois:
            p = np.array(self.pois)
            self.poi_pts.set_data(p[:, 0], p[:, 1])
            self.poi_txt = [ax.annotate(f'POI{i + 1}', (x, y), xytext=(7, 7), fontsize=9,
                                        textcoords='offset points', weight='bold', color='#a07800')
                            for i, (x, y) in enumerate(self.pois)]
        else:
            self.poi_pts.set_data([], [])
        # Identités des personnes (person_identifier)
        with self.tele.lock:
            people = [(pid, p['name'], p['x'], p['y']) for pid, p in self.tele.people.items()]
        for pid, name, x, y in people:
            label = pid + ('' if name == 'inconnu' else f' {name}')
            self.id_txt.append(ax.annotate(label, (x, y), xytext=(7, 4), fontsize=8,
                                           textcoords='offset points', color='#0b5394'))
        # Brouillard de guerre
        exp = self.data.explored
        if self.fog_box.isChecked() and exp is not None:
            img, extent = exp
            a = np.asarray(img)  # allegement
            key = (a.shape, tuple(extent), hash(a.tobytes()))  # allegement
            if key != self._fog_key:  # allegement : recalcul seulement si nouveau
                self._fog_key = key
                rgba = np.zeros(a.shape + (4,), dtype=np.uint8)
                rgba[a == 0] = (15, 15, 23, 255)              # jamais vu : noir
                rgba[a == 1] = (204, 204, 204, 255)           # déjà vu : gris clair
                self.fog.set_data(rgba)
            self.fog.set_extent(extent)  # allegement2 : a chaque fois, comme avant
            self.fog.set_visible(True)
            ax.set_facecolor((0.05, 0.05, 0.08))
            pose = self.data.pose
            if pose is not None:                             # vu en ce moment : blanc
                x, y, yaw = pose
                a = np.linspace(yaw - math.radians(35), yaw + math.radians(35), 12)
                pts = [(x, y)] + [(x + 10 * math.cos(t), y + 10 * math.sin(t)) for t in a]
                self.cone.set_xy(pts)
                self.cone.set_visible(True)
        else:
            self.fog.set_visible(False)
            self.cone.set_visible(False)
            ax.set_facecolor('white')
        self.apply_view()  # correctif-vue

    # ---- navigation sur la carte  # correctif-vue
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

    # ================= Commandes =================
    def build_controls(self):
        box = QtWidgets.QGroupBox('Mission')
        lay = QtWidgets.QVBoxLayout(box)
        self.combo = QtWidgets.QComboBox()
        self.combo.setStyleSheet('font-size: 15px; padding: 4px;')
        self.stack = QtWidgets.QStackedWidget()
        self.fields = {}
        for key, title, params in MISSIONS:
            self.combo.addItem(title, key)
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            self.fields[key] = {}
            for name, label, kind, default, opt in params:
                if kind == 'float':
                    wdg = QtWidgets.QDoubleSpinBox()
                    wdg.setRange(*opt)
                    wdg.setDecimals(1)
                    wdg.setValue(default)
                elif kind == 'choice':
                    wdg = QtWidgets.QComboBox()
                    wdg.addItems(opt)
                else:                                        # listes mises à jour en direct
                    wdg = QtWidgets.QComboBox()
                    wdg.setEditable(kind == 'people')
                    if kind == 'people':
                        wdg.addItem('*')
                form.addRow(label, wdg)
                self.fields[key][name] = wdg
            if not params:
                form.addRow(QtWidgets.QLabel('Le drone se pose immédiatement, là où il est.'))
            self.stack.addWidget(page)
        self.combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        lay.addWidget(self.combo)
        lay.addWidget(self.stack)

        row = QtWidgets.QHBoxLayout()
        buttons = [('▶  Lancer', '#2e7d32', self.launch),
                   ('⏸  Stationnaire', '#546e7a', lambda: self.send({'mission': 'hold'})),
                   ('⌂  Retour à la base', '#1565c0', lambda: self.send({'mission': 'home'})),
                   ('⚠  ATTERRISSAGE D\'URGENCE', '#c62828', lambda: self.send({'mission': 'land'}))]
        for text, color, fn in buttons:
            b = QtWidgets.QPushButton(text)
            b.setStyleSheet(f'background: {color}; color: white; font-weight: bold; '
                            f'padding: 8px; border-radius: 4px;')
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.status = QtWidgets.QLabel('—')
        self.status.setWordWrap(True)
        self.status.setStyleSheet('font-size: 14px; font-weight: bold; color: #0d47a1; '
                                  'background: #e3f2fd; padding: 6px; border-radius: 4px;')
        lay.addWidget(self.status)
        self.feedback = QtWidgets.QLabel('')
        self.feedback.setStyleSheet('color: #555;')
        lay.addWidget(self.feedback)
        return box

    def select_mission(self, key):
        i = [k for k, _, _ in MISSIONS].index(key)
        self.combo.setCurrentIndex(i)

    def launch(self):
        key = self.combo.currentData()
        req = {'mission': key}
        for name, wdg in self.fields[key].items():
            if isinstance(wdg, QtWidgets.QDoubleSpinBox):
                req[name] = wdg.value()
            else:
                txt = wdg.currentData() if wdg.currentData() is not None else wdg.currentText()
                req[name] = txt
        if req.get('direction') == 'anti-horaire':
            req['direction'] = 'anti'
        if key == 'inspect' and not req.get('target'):
            self.log_status('Inspecte : aucun objet connu pour l\'instant')
            return
        if key == 'goto':
            self.dest.set_data([req['x']], [req['y']])
        self.send(req)

    def send(self, req):
        self.req_pub.publish(String(data=json.dumps(req)))
        title = dict((k, t) for k, t, _ in MISSIONS).get(req['mission'], req['mission'])
        self.log_status(f'Ordre envoyé : {title}')

    def log_status(self, text):
        self.feedback.setText(f'{time.strftime("%H:%M:%S")}  {text}')

    # ================= Onglets =================
    def build_tabs(self):
        tabs = QtWidgets.QTabWidget()
        self.tele_label = QtWidgets.QLabel()
        self.tele_label.setFont(QtGui.QFont('Monospace', 10))
        self.tele_label.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.battery = QtWidgets.QProgressBar()
        self.battery.setFormat('Batterie %p %')
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(self.battery)
        lay.addWidget(self.tele_label)
        tabs.addTab(w, 'Vol')

        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['id', 'nom', 'visage', 'vu à', 'temps de vol'])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.journal = QtWidgets.QPlainTextEdit()
        self.journal.setReadOnly(True)
        self.journal.setFont(QtGui.QFont('Monospace', 9))
        lay.addWidget(self.table, 3)
        lay.addWidget(QtWidgets.QLabel('Journal'))
        lay.addWidget(self.journal, 2)
        tabs.addTab(w, 'Personnes')
        self.n_events = 0

        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.poi_list = QtWidgets.QListWidget()
        clear = QtWidgets.QPushButton('Effacer les points d\'intérêt cliqués')
        clear.clicked.connect(lambda: (self.pois.clear(), self.publish_pois()))
        lay.addWidget(QtWidgets.QLabel('Points d\'intérêt = points cliqués (Ctrl+clic) '
                                       '+ personnes trouvées'))
        lay.addWidget(self.poi_list)
        lay.addWidget(clear)
        tabs.addTab(w, 'Points d\'intérêt')
        return tabs

    def refresh_poi_list(self):
        self.poi_list.clear()
        for i, (x, y) in enumerate(self.pois):
            self.poi_list.addItem(f'POI{i + 1}   cliqué      ({x:6.1f}, {y:6.1f})')
        with self.tele.lock:
            for pid, p in sorted(self.tele.people.items()):
                self.poi_list.addItem(f'{pid:6s} {p["name"]:11s} ({p["x"]:6.1f}, {p["y"]:6.1f})')

    def refresh_choices(self):
        """Listes « Qui ? » et « Objet connu », mises à jour sans perdre la sélection."""
        names = ['*']
        if os.path.isdir(FACES_DIR):
            names += sorted(d for d in os.listdir(FACES_DIR)
                            if os.path.isdir(os.path.join(FACES_DIR, d)))
        with self.tele.lock:
            people = sorted(self.tele.people.items())
        names += [n for n in sorted({p['name'] for _, p in people} - {'inconnu'})
                  if n not in names]
        names += [pid for pid, _ in people]
        self.fill(self.fields['find']['who'], [(n, n) for n in names])
        objs = [(f'{pid} ({p["name"]})', pid) for pid, p in people]
        objs += [(f'{oid} ({cls})', oid) for cls, oid, _, _ in self.data.objects
                 if cls != 'person']
        objs += [(f'POI{i + 1} (point cliqué)', f'POI{i + 1}') for i in range(len(self.pois))]
        if time.time() - self.fpv.target_box_time < 5.0:
            objs.append(('cible cliquée dans la vue FPV', 'cible'))
        self.fill(self.fields['inspect']['target'], objs)

    @staticmethod
    def fill(combo, items):
        if combo.view().isVisible():
            return                                   # liste ouverte : on n'y touche pas
        current = combo.currentText()
        if [combo.itemText(i) for i in range(combo.count())] == [t for t, _ in items]:
            return
        combo.blockSignals(True)
        combo.clear()
        for text, data in items:
            combo.addItem(text, data)
        i = combo.findText(current)
        if i >= 0:
            combo.setCurrentIndex(i)
        elif combo.isEditable():
            combo.setEditText(current)
        combo.blockSignals(False)

    # ================= Mises à jour =================
    def update_fpv(self):
        f = self.fpv  # perf-fpv : rien de neuf -> on ne redessine pas
        key = (id(f.image), f.dets_time, f.idents_time, f.target_box_time, f.target_time,
               f.drag_now, f.target_status, f.status, self.fpv_label.width(),
               self.fpv_label.height())
        if key == getattr(self, '_fpv_key', None):
            return
        self._fpv_key = key
        if f.image is not getattr(self, '_fpv_img', None):
            self._fpv_img = f.image
            self._fpv_new = getattr(self, '_fpv_new', 0) + 1
        img = self.fpv.render()
        if img is not None:
            self.fpv_label.show_image(img)

    def update_slow(self):
        d = self.data.snapshot()
        self.map.update(d)
        self.draw_overlays()
        self.canvas.draw_idle()
        status = self.data.status
        self.status.setText(status)
        self.flying = status.startswith('MISSION')
        n_vis = sum(1 for x in self.fpv.dets if x[0] == 'person') \
            if time.time() - self.fpv.dets_time < 1.0 else 0
        self.tele_label.setText(self.tele.telemetry_text(status, self.fpv.target_status, n_vis))
        bat = self.tele.battery
        if bat is not None and bat[0] is not None:
            self.battery.setValue(int(bat[0]))
        with self.tele.lock:
            people = sorted(self.tele.people.items(), key=lambda kv: kv[1]['first_flight'])
            events = list(self.tele.events)
        self.table.setRowCount(len(people))
        for r, (pid, p) in enumerate(people):
            ff = p['first_flight']
            for c, v in enumerate([pid, p['name'], 'oui' if p['face'] else '-', p['first'],
                                   f'{int(ff // 60):02d}:{int(ff % 60):02d}']):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        if len(events) != self.n_events:
            self.journal.setPlainText('\n'.join(f'{h}  (vol {int(ft // 60):02d}:{int(ft % 60):02d})'
                                                f'  {t}' for h, ft, t in events))
            self.journal.verticalScrollBar().setValue(self.journal.verticalScrollBar().maximum())
            self.n_events = len(events)
        self.refresh_choices()
        if self.poi_list.count() != len(self.pois) + len(people):
            self.refresh_poi_list()


def main(args=None):
    import sys  # perf-fpv
    sys.setswitchinterval(0.0005)  # perf-fpv : GIL rendu en 0,5 ms au lieu de 5 ms
    rclpy.init(args=args)
    data = MissionData(node_name='station_map')
    fpv = FpvView(node_name='station_fpv', window=False)
    tele = Telemetry()
    set_default_altitude(float(tele.declare_parameter('altitude', 4.0).value))
    executor = SingleThreadedExecutor()
    for node in (data, fpv, tele):
        executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    import os  # correctif-qt-cv2
    for _var in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):  # correctif-qt-cv2
        os.environ.pop(_var, None)  # correctif-qt-cv2
    app = QtWidgets.QApplication([])
    win = GroundStation(data, fpv, tele)
    win.show()
    tele.get_logger().info('Poste de pilotage ouvert')
    try:
        app.exec_()
    except KeyboardInterrupt:
        pass
    executor.shutdown()
    for node in (data, fpv, tele):
        node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
