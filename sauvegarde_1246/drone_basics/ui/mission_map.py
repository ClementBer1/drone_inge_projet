"""Carte 2D des missions, vue de dessus, mise à jour en direct.

Fonctionne avec TOUTES les missions : elles héritent de WaypointMission,
qui publie mission/status, mission/plan, mission/path et mission/zone.

Affiche, dans le repère odom (x Est vers la droite, y Nord vers le haut) :
  - la zone de la mission, si elle en a une   (mission/zone)
  - la trajectoire prévue (waypoints)         (mission/plan)
  - le chemin en cours, avec détour éventuel  (mission/path)
  - la trajectoire réellement volée           (/drone/odom, historique)
  - les obstacles découverts                  (/drone/obstacles, si publiés)
  - les personnes et véhicules trouvés        (/drone/objects, si publiés)

Automatique : la carte se remet à zéro au début de chaque nouvelle mission
et enregistre une image PNG à la fin, dans ~/drone_inge_projet/maps.
Touche s : enregistrer une image à tout moment.
"""

import math
import os
import threading
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

SAVE_DIR = os.path.expanduser('~/drone_inge_projet/maps')
COLORS = {'person': '#d62728', 'vehicle': '#1f77b4'}


class MissionData(Node):
    """Nœud ROS : reçoit les topics et range les dernières valeurs (lues par l'affichage)."""

    def __init__(self):
        super().__init__('mission_map')
        self.lock = threading.Lock()
        self.zone = None          # tableau (N, 2)
        self.plan = None          # tableau (N, 2)
        self.path = None          # tableau (N, 2) : drone -> détour -> waypoint
        self.trail = []           # positions volées
        self.pose = None          # (x, y, cap en rad)
        self.grid = None          # (image 0/1/2, étendue)
        self.objects = []         # (classe, nom, x, y)
        self.status = 'en attente d\'une mission'
        self.state = None         # WAIT_ODOM, PREPARE, ..., DONE
        self.new_mission = False  # drapeau lu par l'affichage
        self.save_request = False

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'mission/status', self.on_status, latched)
        self.create_subscription(PolygonStamped, 'mission/zone', self.on_zone, latched)
        self.create_subscription(Path, 'mission/plan', self.on_plan, latched)
        self.create_subscription(Path, 'mission/path', self.on_path, 1)
        self.create_subscription(Odometry, '/drone/odom', self.on_odom, 10)
        self.create_subscription(OccupancyGrid, '/drone/obstacles', self.on_grid, latched)
        self.create_subscription(Detection3DArray, '/drone/objects', self.on_objects, 10)

    @staticmethod
    def path_xy(msg):
        return np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    def on_status(self, msg):
        state = msg.data.split('|')[0].strip()
        with self.lock:
            starting = state in ('WAIT_ODOM', 'PREPARE')
            if starting and self.state not in ('WAIT_ODOM', 'PREPARE'):
                # Début d'une nouvelle mission : on efface la précédente
                self.zone = self.plan = self.path = None
                self.trail = []
                self.new_mission = True
            if state == 'DONE' and self.state != 'DONE':
                self.save_request = True      # fin de mission : image automatique
            self.state, self.status = state, msg.data

    def on_zone(self, msg):
        with self.lock:
            self.zone = np.array([[p.x, p.y] for p in msg.polygon.points])

    def on_plan(self, msg):
        with self.lock:
            self.plan = self.path_xy(msg)

    def on_path(self, msg):
        with self.lock:
            self.path = self.path_xy(msg)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.pose = (p.x, p.y, yaw)
            # On n'ajoute un point que si le drone a bougé de plus de 20 cm
            if not self.trail or math.dist(self.trail[-1], (p.x, p.y)) > 0.2:
                self.trail.append((p.x, p.y))

    def on_grid(self, msg):
        w, h, r = msg.info.width, msg.info.height, msg.info.resolution
        data = np.array(msg.data, dtype=np.int16).reshape(h, w)
        img = np.zeros((h, w), dtype=np.uint8)
        img[data >= 50] = 1                   # marge de sécurité
        img[data >= 100] = 2                  # obstacle vu
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        with self.lock:
            self.grid = (img, (ox, ox + w * r, oy, oy + h * r))

    def on_objects(self, msg):
        objs = []
        for d in msg.detections:
            if d.results:
                c = d.bbox.center.position
                objs.append((d.results[0].hypothesis.class_id, d.id, c.x, c.y))
        with self.lock:
            self.objects = objs

    def snapshot(self):
        with self.lock:
            d = dict(zone=self.zone, plan=self.plan, path=self.path,
                     trail=np.array(self.trail) if self.trail else None,
                     pose=self.pose, grid=self.grid, objects=list(self.objects),
                     status=self.status, new_mission=self.new_mission,
                     save=self.save_request)
            self.new_mission = self.save_request = False
            return d


class MissionMap:
    """La fenêtre matplotlib : les éléments sont créés une fois, puis mis à jour."""

    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(11, 8), layout='constrained')
        try:
            self.fig.canvas.manager.set_window_title('Carte de mission')
        except AttributeError:
            pass
        ax = self.ax
        ax.set_aspect('equal')
        ax.set_xlabel('x Est (m)')
        ax.set_ylabel('y Nord (m)')
        ax.grid(True, alpha=0.3)

        cmap = ListedColormap([(1, 1, 1, 0), (0.6, 0.6, 0.6, 0.45), (0.1, 0.1, 0.1, 1)])
        self.grid_img = ax.imshow(np.zeros((1, 1)), origin='lower', cmap=cmap, vmin=0, vmax=2,
                                  interpolation='nearest', zorder=0, extent=(0, 1, 0, 1))
        self.grid_img.set_visible(False)
        self.zone_line, = ax.plot([], [], '--', color='green', lw=2, label='zone à fouiller')
        self.plan_line, = ax.plot([], [], ':', color='#1f77b4', lw=1.5, marker='o', ms=4,
                                  label='trajectoire prévue')
        self.trail_line, = ax.plot([], [], '-', color='#ff7f0e', lw=2.5,
                                   label='trajectoire volée')
        self.path_line, = ax.plot([], [], '-', color='#9467bd', lw=2, marker='s', ms=5,
                                  label='chemin en cours (avec détour)')
        self.goal_mark, = ax.plot([], [], '*', color='#9467bd', ms=16)
        self.drone_mark, = ax.plot([], [], marker=(3, 0, 0), color='black', ms=16, ls='',
                                   label='drone')
        ax.plot([], [], 's', color=(0.1, 0.1, 0.1), label='obstacle')
        ax.plot([], [], 's', color=(0.6, 0.6, 0.6), alpha=0.45, label='marge de sécurité')
        self.person_pts = ax.scatter([], [], s=90, c=COLORS['person'], edgecolors='black',
                                     zorder=5, label='personne trouvée')
        self.vehicle_pts = ax.scatter([], [], s=110, marker='s', c=COLORS['vehicle'],
                                      edgecolors='black', zorder=5, label='véhicule trouvé')
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, framealpha=0.9)
        self.info = ax.text(0.01, 0.99, '', transform=ax.transAxes, va='top', fontsize=10,
                            bbox=dict(boxstyle='round', fc='white', alpha=0.85))
        self.labels = []
        self.plan_numbers = []
        self.plan_drawn = None
        self.view_set = False
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def update(self, d):
        ax = self.ax
        if d['new_mission']:
            for line in (self.zone_line, self.plan_line, self.trail_line, self.path_line,
                         self.goal_mark):
                line.set_data([], [])
            for t in self.plan_numbers:
                t.remove()
            self.plan_numbers, self.plan_drawn, self.view_set = [], None, False
        if d['grid'] is not None:
            img, extent = d['grid']
            self.grid_img.set_data(img)
            self.grid_img.set_extent(extent)
            self.grid_img.set_visible(True)
        if d['zone'] is not None and len(d['zone']):
            z = np.vstack([d['zone'], d['zone'][:1]])
            self.zone_line.set_data(z[:, 0], z[:, 1])
        if d['plan'] is not None and len(d['plan']) and d['plan'] is not self.plan_drawn:
            p = d['plan']
            self.plan_line.set_data(p[:, 0], p[:, 1])
            for t in self.plan_numbers:
                t.remove()
            self.plan_numbers = [ax.annotate(str(i + 1), (x, y), xytext=(4, 4),
                                             textcoords='offset points', fontsize=8,
                                             color='#1f77b4')
                                 for i, (x, y) in enumerate(p)]
            self.plan_drawn = d['plan']
        if d['trail'] is not None:
            self.trail_line.set_data(d['trail'][:, 0], d['trail'][:, 1])
        if d['path'] is not None and len(d['path']) >= 2:
            p = d['path']
            self.path_line.set_data(p[:, 0], p[:, 1])
            self.goal_mark.set_data([p[-1, 0]], [p[-1, 1]])
        if d['pose'] is not None:
            x, y, yaw = d['pose']
            self.drone_mark.set_data([x], [y])
            # Triangle pointé dans la direction du cap (0° = pointe vers le haut)
            self.drone_mark.set_marker((3, 0, math.degrees(yaw) - 90))

        for t in self.labels:
            t.remove()
        self.labels = []
        for cls, artist in (('person', self.person_pts), ('vehicle', self.vehicle_pts)):
            pts = [(x, y) for c, _, x, y in d['objects'] if c == cls]
            artist.set_offsets(np.array(pts) if pts else np.empty((0, 2)))
        for cls, name, x, y in d['objects']:
            self.labels.append(ax.annotate(name, (x, y), xytext=(6, -12),
                                           textcoords='offset points', fontsize=9,
                                           color=COLORS.get(cls, 'black'), weight='bold'))

        n_person = sum(1 for o in d['objects'] if o[0] == 'person')
        n_vehicle = sum(1 for o in d['objects'] if o[0] == 'vehicle')
        n_obst = int((d['grid'][0] == 2).sum()) if d['grid'] is not None else 0
        dist = 0.0
        if d['trail'] is not None and len(d['trail']) > 1:
            dist = float(np.sum(np.linalg.norm(np.diff(d['trail'], axis=0), axis=1)))
        self.info.set_text(f'Mission : {d["status"]}\n'
                           f'Personnes trouvées : {n_person}\nVéhicules trouvés : {n_vehicle}\n'
                           f'Cases d\'obstacle : {n_obst}\nDistance volée : {dist:.0f} m')

        # Cadrage automatique une seule fois (ensuite, zoom libre à la souris)
        if not self.view_set:
            ref = d['zone'] if d['zone'] is not None else d['plan']
            if ref is not None and len(ref):
                m = 6.0
                ax.set_xlim(ref[:, 0].min() - m, ref[:, 0].max() + m)
                ax.set_ylim(ref[:, 1].min() - m, ref[:, 1].max() + m)
                self.view_set = True
            elif d['pose'] is not None:
                ax.set_xlim(d['pose'][0] - 25, d['pose'][0] + 25)
                ax.set_ylim(d['pose'][1] - 25, d['pose'][1] + 25)

        if d['save']:
            self.save()

    def save(self):
        os.makedirs(SAVE_DIR, exist_ok=True)
        name = os.path.join(SAVE_DIR, f'mission_{datetime.now():%Y%m%d_%H%M%S}.png')
        self.fig.savefig(name, dpi=150)
        print(f'Image enregistrée : {name}')

    def on_key(self, event):
        if event.key == 's':
            self.save()


def main(args=None):
    rclpy.init(args=args)
    node = MissionData()
    # ROS tourne dans un fil d'exécution à part ; la fenêtre reste dans le fil principal
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()

    if plt.get_backend().lower() == 'agg':
        node.get_logger().error('Aucun affichage graphique disponible pour matplotlib : '
                                'sudo apt install python3-tk')
    view = MissionMap()
    anim = FuncAnimation(view.fig, lambda _: view.update(node.snapshot()),
                         interval=300, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    del anim
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
