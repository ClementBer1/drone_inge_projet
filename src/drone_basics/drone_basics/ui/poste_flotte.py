"""Poste de pilotage de la FLOTTE (station au sol) : une fenêtre pour tous les drones.

Ne connaît des drones que ce qui arrive par la radio (espace de noms /sol) :
  carte/obstacles, carte/exploree, flotte/origines   (fusion_carte)
  uav_n/drone/odom, uav_n/drone/battery, uav_n/mission/status, uav_n/mission/path,
  uav_n/radio/etat                                    (radio)
et ne leur parle que par la radio : uav_n/mission/request, uav_n/mission/pois.

Fenêtre :
  - à gauche : la CARTE FUSIONNÉE (noir = jamais vu, clair = vu par un drone, rouge/orange =
    obstacles), les drones, leur chemin, la zone que fouille chacun (à sa couleur), la zone
    prévue avant l'envoi (pointillés), l'antenne et sa portée ; une légende déplaçable ;
      molette : zoom  |  glisser : déplacer  |  boutons Tout voir, Centrer sur la flotte
      clic gauche  : destination de « Aller à un point »
      Ctrl + clic  : ajouter un point d'intérêt ;  clic droit : retirer le plus proche
  - à droite : l'état de chaque drone (mission, batterie, radio), les drones à commander,
    la mission et ses réglages, Lancer | Stationnaire | Base | ATTERRISSAGE D'URGENCE.
  - Fouille / Trouve et suis : on dessine UNE zone, coupée en bandes égales, une par drone
    coché (la plus proche de chacun) : pas de chevauchement.
Les coordonnées affichées et saisies sont dans le repère commun « monde » (origine =
départ du premier drone) ; le poste les convertit dans le repère de chaque drone.
"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import json
import math
import threading
import time

import matplotlib

matplotlib.use('QtAgg')
import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped, PoseStamped
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
from matplotlib.widgets import RectangleSelector
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String

from drone_basics.comm.zones import split_zone
from drone_basics.ui.missions import MISSIONS

FLEET_MISSIONS = [m for m in MISSIONS if m[0] not in ('inspect', 'land')]
COLORS = ['#1e88e5', '#43a047', '#fb8c00', '#8e24aa', '#00acc1', '#e53935']
ALTITUDE_STEP = 2.0          # m entre les altitudes de deux drones (option « décalées »)
LINK_LOST_AFTER = 3.0        # s sans position reçue : drone affiché « hors liaison »


def grid_image(msg):
    data = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    o, r = msg.info.origin.position, msg.info.resolution
    extent = (o.x, o.x + msg.info.width * r, o.y, o.y + msg.info.height * r)
    return data, extent


class FleetData(Node):
    """Tout ce que la station reçoit (thread ROS) ; la fenêtre le lit (thread Qt)."""

    def __init__(self):
        super().__init__('poste_flotte')
        self.drones = [d.strip() for d in
                       self.declare_parameter('drones', 'uav_1,uav_2,uav_3').value.split(',')
                       if d.strip()]
        # Repli si fusion_carte ne répond pas : départs alignés (scripts/lancer_essaim_px4.sh)
        spacing = float(self.declare_parameter('depart_espacement_m', 4.0).value)
        self.starts = {d: (0.0, spacing * i) for i, d in enumerate(self.drones)}
        self.origins_t = None                    # dernière réception de flotte/origines
        self.obstacles = self.explored = None
        self.version = 0                         # augmente à chaque nouvelle carte
        self.origins = {'drones': {}, 'antenne': None}
        self.d = {d: {'pos': None, 't': None, 'battery': None, 'status': '—', 'path': [],
                      'radio': {}, 'zone': [], 'name': d} for d in self.drones}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, 'carte/obstacles', self.on_obstacles, latched)
        self.create_subscription(OccupancyGrid, 'carte/exploree', self.on_explored, latched)
        self.create_subscription(String, 'flotte/origines', self.on_origins, latched)
        self.req_pubs, self.poi_pubs = {}, {}
        for d in self.drones:
            self.create_subscription(Odometry, f'{d}/drone/odom',
                                     lambda m, d=d: self.on_odom(d, m), 10)
            self.create_subscription(BatteryState, f'{d}/drone/battery',
                                     lambda m, d=d: self.d[d].update(battery=m.percentage), 10)
            self.create_subscription(String, f'{d}/mission/status',
                                     lambda m, d=d: self.d[d].update(status=m.data), latched)
            self.create_subscription(Path, f'{d}/mission/path',
                                     lambda m, d=d: self.d[d].update(
                                         path=[(p.pose.position.x, p.pose.position.y)
                                               for p in m.poses]), 10)
            self.create_subscription(String, f'{d}/radio/etat',
                                     lambda m, d=d: self.d[d].update(radio=json.loads(m.data)),
                                     10)
            self.create_subscription(PolygonStamped, f'{d}/mission/zone',
                                     lambda m, d=d: self.d[d].update(
                                         zone=[(p.x, p.y) for p in m.polygon.points]), latched)
            self.req_pubs[d] = self.create_publisher(String, f'{d}/mission/request', 10)
            self.poi_pubs[d] = self.create_publisher(Path, f'{d}/mission/pois', latched)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_obstacles(self, msg):
        self.obstacles = grid_image(msg)
        self.version += 1

    def on_explored(self, msg):
        self.explored = grid_image(msg)
        self.version += 1

    def on_origins(self, msg):
        self.origins = json.loads(msg.data)
        self.origins_t = self.now()

    def on_odom(self, d, msg):
        p = msg.pose.pose.position
        self.d[d].update(pos=(p.x, p.y, p.z), t=self.now())

    # ---------- Repères : monde <-> drone ----------
    def offset(self, d):
        o = self.origins.get('drones', {}).get(d)
        return tuple(o) if o else self.starts.get(d)

    def to_world(self, d, xy):
        off = self.offset(d)
        return None if off is None else (xy[0] + off[0], xy[1] + off[1])

    def to_local(self, d, xy):
        off = self.offset(d)
        return None if off is None else (xy[0] - off[0], xy[1] - off[1])

    # ---------- Ordres (par la radio) ----------
    def send(self, d, req):
        self.req_pubs[d].publish(String(data=json.dumps(req)))

    def send_pois(self, d, pois_world):
        msg = Path()
        msg.header.frame_id = 'odom'
        for xy in pois_world:
            local = self.to_local(d, xy)
            if local is None:
                continue
            ps = PoseStamped()
            ps.header.frame_id = 'odom'
            ps.pose.position.x, ps.pose.position.y = local
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.poi_pubs[d].publish(msg)


class FleetStation(QtWidgets.QMainWindow):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.pois = []
        self.map_version = -1
        self.drag = None              # glisser-déplacer de la carte en cours
        self.selector = None          # dessin d'une zone en cours
        self.setWindowTitle('Station au sol — flotte de drones')
        self.resize(1600, 950)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.setCentralWidget(split)
        split.addWidget(self.build_map())
        right = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(right)
        lay.addWidget(self.build_table())
        lay.addWidget(self.build_controls())
        lay.addWidget(QtWidgets.QLabel('Journal'))
        self.journal = QtWidgets.QPlainTextEdit(readOnly=True)
        self.journal.setFont(QtGui.QFont('Monospace', 9))
        lay.addWidget(self.journal, 1)
        split.addWidget(right)
        split.setSizes([1000, 600])
        self.on_mission_changed()
        self.timer = QtCore.QTimer(self, timeout=self.refresh)
        self.timer.start(1000)          # 1 rafraîchissement par seconde : léger

    # ================= Carte =================
    def build_map(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        bar = QtWidgets.QHBoxLayout()
        for text, slot in (('Tout voir', self.view_all), ('Centrer sur la flotte', self.view_fleet),
                           ('+', lambda: self.zoom(1 / 1.5)), ('−', lambda: self.zoom(1.5)),
                           ('Enregistrer l\'image', self.save_image)):
            b = QtWidgets.QPushButton(text)
            if text in ('+', '−'):
                b.setFixedWidth(36)
            b.clicked.connect(slot)
            bar.addWidget(b)
        self.legend_btn = QtWidgets.QPushButton('Masquer la légende')
        self.legend_btn.clicked.connect(self.toggle_legend)
        bar.addWidget(self.legend_btn)
        help_btn = QtWidgets.QPushButton('?')
        help_btn.setFixedWidth(30)
        help_btn.setToolTip('Comment se servir de la carte')
        help_btn.clicked.connect(lambda: QtWidgets.QMessageBox.information(
            self, 'Carte', 'Molette : zoom (autour de la souris)\n'
            'Clic gauche maintenu + glisser : déplacer la carte\n'
            'Clic : « Aller à un point »\n'
            'Ctrl + clic : ajouter un point d\'intérêt\n'
            'Clic droit : retirer le point d\'intérêt le plus proche'))
        bar.addWidget(help_btn)
        bar.addStretch()
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar)
        self.fig = Figure()
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.98, bottom=0.07)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setFocusPolicy(QtCore.Qt.ClickFocus)
        lay.addWidget(self.canvas, 1)       # la carte prend toute la hauteur libre
        ax = self.ax = self.fig.add_subplot(111)
        ax.set_aspect('equal', adjustable='box')
        ax.set_facecolor('#202020')
        ax.set_xlabel('x Est (m)')
        ax.set_ylabel('y Nord (m)')
        ax.set_xlim(-60, 60)
        ax.set_ylim(-60, 60)
        ax.grid(True, color='#555555', linewidth=0.4, alpha=0.6)
        # Brouillard : -1 jamais vu (transparent sur fond sombre), 0 vu (clair)
        self.fog = ax.imshow(np.zeros((2, 2)), origin='lower', extent=(0, 1, 0, 1),
                             cmap=ListedColormap(['#00000000', '#d8d8d8']), vmin=0, vmax=1,
                             interpolation='nearest', zorder=1)
        # Obstacles : 0 libre (transparent), 1 marge, 2 survolable, 3 infranchissable
        self.obst = ax.imshow(np.zeros((2, 2)), origin='lower', extent=(0, 1, 0, 1),
                              cmap=ListedColormap(['#00000000', '#ef9a9a', '#ffa726', '#b71c1c']),
                              vmin=0, vmax=3, interpolation='nearest', zorder=2)
        self.antenna, = ax.plot([], [], marker='^', color='white', markersize=12,
                                markeredgecolor='black', linestyle='', zorder=6)
        self.range_circle = Circle((0, 0), 1, fill=False, linestyle='--', color='white',
                                   alpha=0.6, visible=False, zorder=3)
        ax.add_patch(self.range_circle)
        self.poi_marks, = ax.plot([], [], marker='*', color='gold', markersize=14,
                                  markeredgecolor='black', linestyle='', zorder=7)
        self.dest, = ax.plot([], [], marker='x', color='white', markersize=12, mew=3,
                             linestyle='', zorder=7)
        self.markers, self.paths, self.labels, self.zones, self.previews = {}, {}, {}, {}, {}
        for i, d in enumerate(self.data.drones):
            c = self.color(i)
            # Zone que le drone fouille VRAIMENT (envoyée par le drone) : pleine
            self.zones[d] = Polygon([[0, 0]], closed=True, facecolor=c, edgecolor=c, alpha=0.18,
                                    linewidth=2, visible=False, zorder=3)
            ax.add_patch(self.zones[d])
            # Zone PRÉVUE (découpage avant l'envoi) : pointillés
            self.previews[d] = Rectangle((0, 0), 0, 0, fill=False, edgecolor=c, linewidth=2,
                                         linestyle='--', visible=False, zorder=4)
            ax.add_patch(self.previews[d])
            self.paths[d], = ax.plot([], [], color=c, linewidth=1.5, zorder=5)
            self.markers[d], = ax.plot([], [], marker='o', color=c, markersize=11,
                                       markeredgecolor='black', linestyle='', zorder=8)
            self.labels[d] = ax.text(0, 0, d, color=c, fontsize=10, fontweight='bold',
                                     visible=False, zorder=9,
                                     bbox=dict(facecolor='black', alpha=0.4, edgecolor='none',
                                               pad=1))
        self.build_legend()
        for name, slot in (('button_press_event', self.on_press),
                           ('motion_notify_event', self.on_motion),
                           ('button_release_event', self.on_release),
                           ('scroll_event', self.on_scroll)):
            self.canvas.mpl_connect(name, slot)
        return w

    @staticmethod
    def color(i):
        return COLORS[i % len(COLORS)]

    def build_legend(self):
        H = []
        H.append(Patch(facecolor='#202020', edgecolor='#888888', label='Jamais vu'))
        H.append(Patch(facecolor='#d8d8d8', edgecolor='#888888', label='Vu par un drone'))
        H.append(Patch(facecolor='#b71c1c', label='Obstacle (bloque)'))
        H.append(Patch(facecolor='#ffa726', label='Obstacle survolable'))
        H.append(Patch(facecolor='#ef9a9a', label='Marge de sécurité'))
        for i, d in enumerate(self.data.drones):
            H.append(Line2D([], [], marker='o', color=self.color(i), markeredgecolor='black',
                            markersize=9, label=f'{d} + chemin'))
        H.append(Patch(facecolor='#9e9e9e', alpha=0.4, edgecolor='#616161',
                       label='Zone du drone'))
        H.append(Patch(fill=False, edgecolor='#616161', linestyle='--',
                       label='Zone prévue'))
        H.append(Line2D([], [], marker='^', color='white', markeredgecolor='black',
                        linestyle='', markersize=10, label='Antenne sol'))
        H.append(Line2D([], [], color='#616161', linestyle='--', label='Portée radio'))
        H.append(Line2D([], [], marker='*', color='gold', markeredgecolor='black',
                        linestyle='', markersize=12, label='Point d\'intérêt'))
        H.append(Line2D([], [], marker='x', color='#424242', mew=2, linestyle='',
                        markersize=9, label='Destination'))
        # À côté de la carte, collée au bord droit (jamais par-dessus les drones)
        self.legend = self.fig.legend(handles=H, loc='upper right', bbox_to_anchor=(0.995, 0.98),
                                      fontsize=8, framealpha=1.0, markerscale=0.8,
                                      handlelength=1.6, labelspacing=0.45, borderpad=0.5,
                                      title='Légende', title_fontsize=9)
        self.fig.subplots_adjust(left=0.07, right=0.75, top=0.98, bottom=0.07)
        self.canvas.mpl_connect('resize_event', lambda e: self.fit_legend())

    def fit_legend(self):
        """Laisse à la carte toute la largeur que la légende n'occupe pas."""
        right = 0.98
        if self.legend.get_visible():
            try:
                r = self.fig.canvas.get_renderer()
                w = self.legend.get_window_extent(r).width / max(self.fig.bbox.width, 1)
                right = max(0.4, 0.995 - w - 0.02)
            except Exception:
                right = 0.75
        self.fig.subplots_adjust(right=right)
        self.canvas.draw_idle()

    def toggle_legend(self):
        self.legend.set_visible(not self.legend.get_visible())
        show = self.legend.get_visible()
        self.legend_btn.setText('Masquer la légende' if show else 'Afficher la légende')
        self.fit_legend()

    # ---------- Navigation : molette, glisser, boutons ----------
    def zoom(self, factor, center=None):
        ax = self.ax
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        cx, cy = center if center else ((x0 + x1) / 2, (y0 + y1) / 2)
        ax.set_xlim(cx + (x0 - cx) * factor, cx + (x1 - cx) * factor)
        ax.set_ylim(cy + (y0 - cy) * factor, cy + (y1 - cy) * factor)
        self.canvas.draw_idle()

    def on_scroll(self, ev):
        if ev.inaxes is self.ax and ev.xdata is not None:
            self.zoom(1 / 1.25 if ev.button == 'up' else 1.25, (ev.xdata, ev.ydata))

    def fit(self, xs, ys, margin):
        if not xs:
            return
        self.ax.set_xlim(min(xs) - margin, max(xs) + margin)
        self.ax.set_ylim(min(ys) - margin, max(ys) + margin)
        self.canvas.draw_idle()

    def fleet_points(self):
        pts = []
        for d in self.data.drones:
            s = self.data.d[d]
            if s['pos']:
                p = self.data.to_world(d, s['pos'][:2])
                if p:
                    pts.append(p)
        return pts

    def view_fleet(self):
        pts = self.fleet_points()
        self.fit([p[0] for p in pts], [p[1] for p in pts], 25.0)

    def view_all(self):
        pts = self.fleet_points()
        if self.data.explored is not None:
            grid, (x0, x1, y0, y1) = self.data.explored
            iy, ix = np.nonzero(grid >= 0)
            if len(ix):
                r = (x1 - x0) / grid.shape[1]
                pts += [(x0 + ix.min() * r, y0 + iy.min() * r),
                        (x0 + (ix.max() + 1) * r, y0 + (iy.max() + 1) * r)]
        pts += [(z[0], z[2]) for z in self.planned_zones() if z] + \
               [(z[1], z[3]) for z in self.planned_zones() if z]
        self.fit([p[0] for p in pts], [p[1] for p in pts], 10.0)

    def save_image(self):
        name = os.path.expanduser(f'~/drone_inge_projet/maps/flotte_{time.strftime("%Y%m%d_%H%M%S")}.png')
        os.makedirs(os.path.dirname(name), exist_ok=True)
        self.fig.savefig(name, dpi=150)
        self.log(f'Image enregistrée : {name}')

    # ---------- Souris ----------
    def on_press(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None or self.selector is not None:
            return
        if ev.button == 1:
            self.drag = {'px': (ev.x, ev.y), 'xlim': self.ax.get_xlim(),
                         'ylim': self.ax.get_ylim(), 'moved': False,
                         'xy': (ev.xdata, ev.ydata),
                         'ctrl': ev.key is not None and 'control' in ev.key}
        elif ev.button == 3 and self.pois:
            xy = (ev.xdata, ev.ydata)
            i = min(range(len(self.pois)), key=lambda k: math.dist(self.pois[k], xy))
            self.pois.pop(i)
            self.publish_pois()

    def on_motion(self, ev):
        g = self.drag
        if g is None:
            return
        dx_px, dy_px = ev.x - g['px'][0], ev.y - g['px'][1]
        if not g['moved'] and math.hypot(dx_px, dy_px) < 6:
            return                                    # petit tremblement : c'est un clic
        g['moved'] = True
        bbox = self.ax.get_window_extent()
        (x0, x1), (y0, y1) = g['xlim'], g['ylim']
        dx = dx_px * (x1 - x0) / bbox.width
        dy = dy_px * (y1 - y0) / bbox.height
        self.ax.set_xlim(x0 - dx, x1 - dx)
        self.ax.set_ylim(y0 - dy, y1 - dy)
        self.canvas.draw_idle()

    def on_release(self, ev):
        g, self.drag = self.drag, None
        if g is None or g['moved'] or ev.button != 1:
            return
        xy = g['xy']
        if g['ctrl']:
            self.pois.append(xy)
            self.publish_pois()
        else:
            self.select_mission('goto')
            self.fields['goto']['x'].setValue(xy[0])
            self.fields['goto']['y'].setValue(xy[1])
            self.dest.set_data([xy[0]], [xy[1]])
            self.canvas.draw_idle()

    def publish_pois(self):
        for d in self.data.drones:
            self.data.send_pois(d, self.pois)
        self.poi_marks.set_data([p[0] for p in self.pois], [p[1] for p in self.pois])
        self.canvas.draw_idle()
        self.log(f'{len(self.pois)} point(s) d\'intérêt envoyé(s) à toute la flotte')

    # ---------- Zone de fouille partagée ----------
    def start_zone_drawing(self):
        if self.selector is not None:
            return
        self.log('Dessine la zone : clique-glisse sur la carte')
        self.draw_btn.setText('Dessin en cours… (clique-glisse sur la carte)')
        self.selector = RectangleSelector(self.ax, self.on_zone_drawn, useblit=False,
                                          button=[1], minspanx=2, minspany=2,
                                          spancoords='data', interactive=False,
                                          props=dict(facecolor='white', alpha=0.2,
                                                     edgecolor='white'))

    def on_zone_drawn(self, press, release):
        x0, x1 = sorted((press.xdata, release.xdata))
        y0, y1 = sorted((press.ydata, release.ydata))
        for w, v in zip(self.zone_fields, (x0, x1, y0, y1)):
            w.setValue(round(v, 1))
        self.selector.set_active(False)
        self.selector = None
        self.draw_btn.setText('Dessiner la zone sur la carte')
        self.log(f'Zone : x {x0:.0f} à {x1:.0f} m, y {y0:.0f} à {y1:.0f} m '
                 f'({(x1 - x0) * (y1 - y0):.0f} m²)')
        self.refresh()

    def clear_zone(self):
        for w in self.zone_fields:
            w.setValue(0.0)
        self.refresh()

    def zone(self):
        x0, x1, y0, y1 = (w.value() for w in self.zone_fields)
        return (x0, x1, y0, y1) if x1 - x0 >= 2 and y1 - y0 >= 2 else None

    def planned_zones(self):
        """Part de la zone de chaque drone sélectionné (dans l'ordre de data.drones)."""
        key = self.combo.currentData()
        rect = self.zone()
        out = {d: None for d in self.data.drones}
        if key not in ('search', 'find') or rect is None:
            return list(out.values())
        chosen = self.selected()
        pos = []
        for d in chosen:
            s = self.data.d[d]
            pos.append(self.data.to_world(d, s['pos'][:2]) if s['pos'] else None)
        for d, part in zip(chosen, split_zone(rect, pos)):
            out[d] = part
        return list(out.values())

    # ================= État des drones =================
    def build_table(self):
        self.table = QtWidgets.QTableWidget(len(self.data.drones), 6)
        self.table.setHorizontalHeaderLabels(['Drone', 'Mission', 'Batterie', 'Radio',
                                              'Pertes', 'Débit'])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setMaximumHeight(40 + 32 * len(self.data.drones))
        for i, d in enumerate(self.data.drones):
            item = QtWidgets.QTableWidgetItem(d)
            item.setForeground(QtGui.QColor(self.color(i)))
            item.setFont(QtGui.QFont('Sans', 10, QtGui.QFont.Bold))
            self.table.setItem(i, 0, item)
        return self.table

    # ================= Ordres =================
    def build_controls(self):
        box = QtWidgets.QGroupBox('Ordres')
        lay = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('Drones :'))
        self.checks = {}
        for i, d in enumerate(self.data.drones):
            cb = QtWidgets.QCheckBox(d, checked=True)
            cb.setStyleSheet(f'color: {self.color(i)}; font-weight: bold;')
            cb.toggled.connect(lambda _: self.refresh())
            self.checks[d] = cb
            row.addWidget(cb)
        all_btn = QtWidgets.QPushButton('Tous')
        all_btn.clicked.connect(lambda: [c.setChecked(True) for c in self.checks.values()])
        row.addWidget(all_btn)
        row.addStretch()
        lay.addLayout(row)
        self.stagger = QtWidgets.QCheckBox(
            f'Altitudes décalées (+{ALTITUDE_STEP:.0f} m par drone, pour qu\'ils ne se croisent '
            'pas à la même hauteur)', checked=True)
        lay.addWidget(self.stagger)

        self.combo = QtWidgets.QComboBox()
        self.stack = QtWidgets.QStackedWidget()
        self.fields = {}
        for key, title, params in FLEET_MISSIONS:
            self.combo.addItem(title, key)
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            self.fields[key] = {}
            for name, label, kind, default, opts in params:
                if key in ('search', 'find') and name == 'size':
                    label += ' — si aucune zone dessinée'
                if kind == 'float':
                    w = QtWidgets.QDoubleSpinBox()
                    w.setRange(*opts)
                    w.setDecimals(1)
                    w.setValue(default)
                elif kind == 'choice':
                    w = QtWidgets.QComboBox()
                    w.addItems(opts)
                    w.setCurrentText(default)
                else:                                # texte libre (ex. qui suivre)
                    w = QtWidgets.QLineEdit(str(default))
                form.addRow(label, w)
                self.fields[key][name] = w
            self.stack.addWidget(page)
        self.combo.currentIndexChanged.connect(self.on_mission_changed)
        lay.addWidget(self.combo)
        lay.addWidget(self.stack)
        lay.addWidget(self.build_zone_box())

        row = QtWidgets.QHBoxLayout()
        for text, slot, style in (
                ('Lancer', self.launch, 'background: #1565c0; color: white;'),
                ('Stationnaire', lambda: self.command('hold'), ''),
                ('Retour à la base', lambda: self.command('home'), ''),
                ('ATTERRISSAGE D\'URGENCE', lambda: self.command('land'),
                 'background: #c62828; color: white;')):
            b = QtWidgets.QPushButton(text)
            b.setStyleSheet(style + ' font-weight: bold; padding: 8px;')
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.feedback = QtWidgets.QLabel('')
        self.feedback.setWordWrap(True)
        lay.addWidget(self.feedback)
        return box

    def build_zone_box(self):
        self.zone_box = QtWidgets.QGroupBox(
            'Zone de fouille, partagée entre les drones cochés (une bande chacun)')
        lay = QtWidgets.QGridLayout(self.zone_box)
        self.zone_fields = []
        for k, name in enumerate(('x min', 'x max', 'y min', 'y max')):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(-1000, 1000)
            w.setDecimals(1)
            w.setSuffix(' m')
            w.valueChanged.connect(lambda _: self.refresh())
            lay.addWidget(QtWidgets.QLabel(name), k // 2, (k % 2) * 2)
            lay.addWidget(w, k // 2, (k % 2) * 2 + 1)
            self.zone_fields.append(w)
        self.draw_btn = QtWidgets.QPushButton('Dessiner la zone sur la carte')
        self.draw_btn.clicked.connect(self.start_zone_drawing)
        clear = QtWidgets.QPushButton('Effacer la zone')
        clear.clicked.connect(self.clear_zone)
        lay.addWidget(self.draw_btn, 2, 0, 1, 3)
        lay.addWidget(clear, 2, 3)
        return self.zone_box

    def on_mission_changed(self, *_):
        self.stack.setCurrentIndex(self.combo.currentIndex())
        self.zone_box.setVisible(self.combo.currentData() in ('search', 'find'))
        self.refresh()

    def select_mission(self, key):
        self.combo.setCurrentIndex([k for k, _, _ in FLEET_MISSIONS].index(key))

    def selected(self):
        return [d for d in self.data.drones if self.checks[d].isChecked()]

    def form_values(self, key):
        req = {'mission': key}
        for name, w in self.fields[key].items():
            if isinstance(w, QtWidgets.QDoubleSpinBox):
                req[name] = w.value()
            elif isinstance(w, QtWidgets.QComboBox):
                req[name] = w.currentText()
            else:
                req[name] = w.text().strip() or '*'
        if req.get('direction') == 'anti-horaire':
            req['direction'] = 'anti'
        return req

    def launch(self):
        key = self.combo.currentData()
        base = self.form_values(key)
        zones = dict(zip(self.data.drones, self.planned_zones()))
        if key in ('search', 'find') and self.zone() is None and len(self.selected()) > 1:
            self.log('Aucune zone dessinée : chaque drone fouille autour de SON départ '
                     '(les zones vont se chevaucher)')
        sent = []
        for i, d in enumerate(self.data.drones):
            if d not in self.selected():
                continue
            req = dict(base)
            if 'altitude' in req and self.stagger.isChecked():
                req['altitude'] += ALTITUDE_STEP * i
            if key == 'goto' or zones[d] is not None:
                off = self.data.offset(d)
                if off is None:
                    self.log(f'{d} : repère encore inconnu (pas de GPS reçu), ordre non envoyé')
                    continue
                if key == 'goto':
                    req['x'], req['y'] = req['x'] - off[0], req['y'] - off[1]
                else:                                # sa bande, dans SON repère
                    x0, x1, y0, y1 = zones[d]
                    req['zone'] = [x0 - off[0], x1 - off[0], y0 - off[1], y1 - off[1]]
            self.data.send(d, req)
            sent.append(d)
        if key == 'goto':
            self.dest.set_data([base['x']], [base['y']])
        title = dict((k, t) for k, t, _ in FLEET_MISSIONS)[key]
        self.log(f'{title} -> {", ".join(sent) or "aucun drone"}')

    def command(self, name):
        targets = self.selected()
        for d in targets:
            self.data.send(d, {'mission': name})
        titles = {'hold': 'Stationnaire', 'home': 'Retour à la base', 'land': 'ATTERRISSAGE'}
        self.log(f'{titles[name]} -> {", ".join(targets) or "aucun drone"}')

    def log(self, text):
        line = f'{time.strftime("%H:%M:%S")}  {text}'
        self.feedback.setText(line)
        self.journal.appendPlainText(line)

    # ================= Rafraîchissement =================
    def refresh(self):
        if not hasattr(self, 'table'):
            return                                    # fenêtre en construction
        data, now = self.data, self.data.now()
        if not getattr(self, 'warned_drones', False) and \
                all(st['t'] is None for st in data.d.values()):
            self.started_d = getattr(self, 'started_d', None) or time.monotonic()
            if time.monotonic() - self.started_d > 10.0:
                self.warned_drones = True
                self.log('ATTENTION : rien reçu des drones depuis 10 s. PX4 et '
                         'swarm.launch.py tournent-ils ? (ros2 topic hz /uav_1/drone/odom)')
        if data.origins_t is None and not getattr(self, 'warned_fusion', False):
            self.started = getattr(self, 'started', None) or time.monotonic()
            if time.monotonic() - self.started > 10.0:
                self.warned_fusion = True
                self.log('ATTENTION : aucun message de fusion_carte (repères, carte commune). '
                         'Drones placés à leur départ déclaré. Voir le terminal de sol.launch.py')
        if data.version != self.map_version:
            self.map_version = data.version
            if data.explored is not None:
                grid, extent = data.explored
                self.fog.set_data((grid >= 0).astype(np.uint8))
                self.fog.set_extent(extent)
            if data.obstacles is not None:
                grid, extent = data.obstacles
                level = np.select([grid >= 100, grid >= 80, grid >= 50], [3, 2, 1], 0)
                self.obst.set_data(level.astype(np.uint8))
                self.obst.set_extent(extent)
        # Antenne : au départ du drone 1 (origine du monde) tant que le GPS ne dit rien
        ant = data.origins.get('antenne') or ((0.0, 0.0) if data.origins.get('drones') else None)
        if ant:
            self.antenna.set_data([ant[0]], [ant[1]])
            radios = [s['radio'] for s in data.d.values() if s['radio']]
            if radios:
                self.range_circle.set_center(ant)
                self.range_circle.set_radius(radios[0].get('portee_m', 0))
                self.range_circle.set_visible(True)

        for d, part in zip(data.drones, self.planned_zones()):
            r = self.previews[d]
            if part is None:
                r.set_visible(False)
            else:
                r.set_bounds(part[0], part[2], part[1] - part[0], part[3] - part[2])
                r.set_visible(True)

        for i, d in enumerate(data.drones):
            s = data.d[d]
            pos = data.to_world(d, s['pos'][:2]) if s['pos'] else None
            fresh = s['t'] is not None and now - s['t'] < LINK_LOST_AFTER
            if pos:
                self.markers[d].set_data([pos[0]], [pos[1]])
                self.markers[d].set_alpha(1.0 if fresh else 0.35)   # pâle : position ancienne
                self.labels[d].set_position((pos[0] + 1.5, pos[1] + 1.5))
                self.labels[d].set_text(f'{d}  {s["pos"][2]:.0f} m')
                self.labels[d].set_visible(True)
                path = [data.to_world(d, p) for p in s['path']]
                self.paths[d].set_data([p[0] for p in path], [p[1] for p in path])
            zone = [data.to_world(d, p) for p in s['zone']] if data.offset(d) else []
            if len(zone) >= 3:
                self.zones[d].set_xy(zone)
                self.zones[d].set_visible(True)
            else:
                self.zones[d].set_visible(False)
            self.update_row(i, s, fresh, pos)
        self.canvas.draw_idle()

    def update_row(self, i, s, fresh, pos):
        status = s['status']
        if not fresh:
            status = 'HORS LIAISON — ' + status
        elif pos is None:
            status = '(pas encore de position) ' + status
        elif self.data.origins_t is None:
            status = '[fusion_carte muette] ' + status
        elif self.data.origins.get('source', {}).get(s['name']) == 'depart':
            status = '[sans GPS] ' + status
        r = s['radio']
        cells = [status,
                 '—' if s['battery'] is None else f'{100 * s["battery"]:.0f} %',
                 f'{100 * r["qualite"]:.0f} %' if r else '—',
                 f'{100 * r["pertes"]:.0f} %' if r else '—',
                 f'{r["debit_ko_s"]:.1f} ko/s' if r else '—']
        for j, text in enumerate(cells, start=1):
            item = QtWidgets.QTableWidgetItem(text)
            if j == 1 and not fresh:
                item.setForeground(QtGui.QColor('#c62828'))
            self.table.setItem(i, j, item)


def main(args=None):
    rclpy.init(args=args)
    data = FleetData()
    executor = SingleThreadedExecutor()
    executor.add_node(data)
    threading.Thread(target=executor.spin, daemon=True).start()
    app = QtWidgets.QApplication([])
    win = FleetStation(data)
    win.show()
    data.get_logger().info('Station au sol ouverte')
    try:
        app.exec_()
    except KeyboardInterrupt:
        pass
    executor.shutdown()
    data.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
