"""Poste de pilotage de la FLOTTE (station au sol) : une fenêtre pour tous les drones.

Ne connaît des drones que ce qui arrive par la radio (espace de noms /sol) :
  carte/obstacles, carte/exploree, flotte/origines   (fusion_carte)
  uav_n/drone/odom, uav_n/drone/battery, uav_n/mission/status, uav_n/mission/path,
  uav_n/radio/etat                                    (radio)
et ne leur parle que par la radio : uav_n/mission/request, uav_n/mission/pois.

Fenêtre :
  - à gauche : la CARTE FUSIONNÉE (noir = jamais vu, clair = vu par un drone, rouge/orange =
    obstacles), les drones, leur chemin, l'antenne et sa portée ;
      clic gauche  : destination de « Aller à un point »
      Ctrl + clic  : ajouter un point d'intérêt ;  clic droit : retirer le plus proche
  - à droite : l'état de chaque drone (mission, batterie, radio), les drones à commander,
    la mission et ses réglages, Lancer | Stationnaire | Base | ATTERRISSAGE D'URGENCE.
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
from geometry_msgs.msg import PoseStamped
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String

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
        self.obstacles = self.explored = None
        self.version = 0                         # augmente à chaque nouvelle carte
        self.origins = {'drones': {}, 'antenne': None}
        self.d = {d: {'pos': None, 't': None, 'battery': None, 'status': '—', 'path': [],
                      'radio': {}} for d in self.drones}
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

    def on_odom(self, d, msg):
        p = msg.pose.pose.position
        self.d[d].update(pos=(p.x, p.y, p.z), t=self.now())

    # ---------- Repères : monde <-> drone ----------
    def offset(self, d):
        o = self.origins.get('drones', {}).get(d)
        return tuple(o) if o else None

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
        split.setSizes([950, 650])
        self.timer = QtCore.QTimer(self, timeout=self.refresh)
        self.timer.start(1000)          # 1 rafraîchissement par seconde : léger

    # ================= Carte =================
    def build_map(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.fig = Figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, w)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        ax = self.ax = self.fig.add_subplot(111)
        ax.set_aspect('equal')
        ax.set_facecolor('#202020')
        ax.set_xlabel('x Est (m)')
        ax.set_ylabel('y Nord (m)')
        ax.set_xlim(-60, 60)
        ax.set_ylim(-60, 60)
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
        self.markers, self.paths, self.labels = {}, {}, {}
        for i, d in enumerate(self.data.drones):
            c = COLORS[i % len(COLORS)]
            self.paths[d], = ax.plot([], [], color=c, linewidth=1.5, zorder=4)
            self.markers[d], = ax.plot([], [], marker='o', color=c, markersize=11,
                                       markeredgecolor='black', linestyle='', zorder=8)
            self.labels[d] = ax.text(0, 0, d, color=c, fontsize=10, fontweight='bold',
                                     visible=False, zorder=9)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        return w

    def on_click(self, ev):
        if ev.inaxes is not self.ax or self.toolbar.mode or ev.xdata is None:
            return
        xy = (ev.xdata, ev.ydata)
        ctrl = ev.key is not None and 'control' in ev.key
        if ev.button == 1 and ctrl:
            self.pois.append(xy)
            self.publish_pois()
        elif ev.button == 1:
            self.select_mission('goto')
            self.fields['goto']['x'].setValue(xy[0])
            self.fields['goto']['y'].setValue(xy[1])
        elif ev.button == 3 and self.pois:
            i = min(range(len(self.pois)), key=lambda k: math.dist(self.pois[k], xy))
            self.pois.pop(i)
            self.publish_pois()

    def publish_pois(self):
        for d in self.data.drones:
            self.data.send_pois(d, self.pois)
        self.poi_marks.set_data([p[0] for p in self.pois], [p[1] for p in self.pois])
        self.log(f'{len(self.pois)} point(s) d\'intérêt envoyé(s) à toute la flotte')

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
            item.setForeground(QtGui.QColor(COLORS[i % len(COLORS)]))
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
            cb.setStyleSheet(f'color: {COLORS[i % len(COLORS)]}; font-weight: bold;')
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
        self.combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        lay.addWidget(self.combo)
        lay.addWidget(self.stack)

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
        sent = []
        for i, d in enumerate(self.data.drones):
            if d not in self.selected():
                continue
            req = dict(base)
            if 'altitude' in req and self.stagger.isChecked():
                req['altitude'] += ALTITUDE_STEP * i
            if key == 'goto':
                local = self.data.to_local(d, (req['x'], req['y']))
                if local is None:
                    self.log(f'{d} : repère encore inconnu (pas de GPS reçu), ordre non envoyé')
                    continue
                req['x'], req['y'] = local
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
        data, now = self.data, self.data.now()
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
        ant = data.origins.get('antenne')
        if ant:
            self.antenna.set_data([ant[0]], [ant[1]])
            radios = [s['radio'] for s in data.d.values() if s['radio']]
            if radios:
                self.range_circle.set_center(ant)
                self.range_circle.set_radius(radios[0].get('portee_m', 0))
                self.range_circle.set_visible(True)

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
            self.update_row(i, s, fresh, pos)
        self.canvas.draw_idle()

    def update_row(self, i, s, fresh, pos):
        status = s['status']
        if not fresh:
            status = 'HORS LIAISON — ' + status
        elif pos is None:
            status = '(repère en cours de calcul) ' + status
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
