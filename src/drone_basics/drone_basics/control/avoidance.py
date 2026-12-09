"""Évitement d'obstacles, réutilisable par n'importe quelle mission (composition).

Une mission crée un Avoider et lui demande, à chaque cycle, vers où aller :
    self.avoider = Avoider(self, reference)
    etat, cible = self.avoider.compute(position_xy, but_xy)

L'Avoider s'occupe de tout le reste :
  - écouter le nuage de profondeur et TF pour construire la grille des obstacles ;
  - vérifier la ligne droite vers le but, calculer un détour A* si besoin ;
  - publier la grille sur /drone/obstacles (RViz, carte 2D).

Mode 2,5D (paramètre max_climb > 0) : la carte retient la hauteur des obstacles ;
le drone peut passer PAR-DESSUS ce qui n'est pas trop haut (voir planning.py).
altitude_ahead() donne l'altitude à prendre pour les prochains mètres.

`reference` est une fonction qui renvoie (centre_xy, altitude_de_vol) ou None tant que
la mission ne connaît pas encore son point de départ.
"""

import math
import os
import shutil
from datetime import datetime

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

from drone_basics.comm.codes import encode_heights
from drone_basics.common.drone_files import per_drone_file
from drone_basics.control.planning import ObstacleGrid, transform_points

# Carte des obstacles partagée entre les missions (enregistrée à la fin d'une mission)
MAP_FILE = os.path.expanduser('~/drone_inge_projet/maps/carte_obstacles.npz')

# États renvoyés par compute()
LIBRE = 'libre'                          # ligne droite libre vers le but
DETOUR = 'detour'                        # on suit un détour
BLOQUE = 'bloque'                        # aucun chemin pour l'instant : rester sur place
BUT_DANS_OBSTACLE = 'but_dans_obstacle'  # le but lui-même est dans un obstacle


class Avoider:
    def __init__(self, node, reference):
        self.node = node
        self.reference = reference
        P = lambda name, default: node.declare_parameter(name, default).value
        self.band_below = P('obstacle_band_below', 1.5)   # m sous l'altitude de vol
        self.band_above = P('obstacle_band_above', 2.0)   # (ancien réglage, plus utilisé)
        # 2,5D : de combien on peut monter au-dessus de l'altitude de vol (0 = 2D, contourner)
        self.max_climb = P('max_climb', 0.0)
        self.v_clearance = P('vertical_clearance', 1.5)   # m au-dessus des obstacles survolés
        self.climb_weight = P('climb_weight', 3.0)        # 1 m de montée = 3 m de détour
        self.tan_half_vfov = math.tan(math.radians(P('camera_vfov_deg', 58.0)) / 2)
        self.max_range = P('obstacle_max_range', 12.0)    # m : portée utilisée de la profondeur
        self.detour_radius = P('detour_radius', 0.5)      # m : point de détour atteint
        self.grid_cfg = dict(resolution=P('grid_resolution', 0.5),
                             inflation=P('safety_radius', 1.5),
                             min_hits=P('min_hits', 3))

        self.grid = None
        self.flight_z = None
        self.detour = []
        self.stuck_since = None
        self.last_plan = -1e9

        self.map_file = per_drone_file(node, MAP_FILE)   # une carte par drone en essaim

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        node.create_subscription(PointCloud2, 'drone/depth/points_filtered', self.on_cloud, 5)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = node.create_publisher(OccupancyGrid, 'drone/obstacles', latched)
        # Pour la base : SES obstacles avec leur hauteur (jamais ceux reçus des autres)
        self.heights_pub = node.create_publisher(OccupancyGrid, 'drone/obstacles_hauteur',
                                                 latched)
        node.create_timer(1.0, self.publish_grid)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    # ---------- Construction de la carte ----------
    def ensure_ready(self):
        """Crée la grille (si besoin) et règle le mode 2,5D, dès que la référence est connue."""
        ref = self.reference()
        if ref is None:
            return False
        center, self.flight_z = ref
        if self.grid is None:
            self.grid = ObstacleGrid(center=center, **self.grid_cfg)
        if self.max_climb > 0 and self.grid.cruise != self.flight_z:
            self.grid.configure_altitude(self.flight_z, self.flight_z + self.max_climb,
                                         self.v_clearance, self.climb_weight)
        elif self.grid.cruise is None:
            self.grid.cruise = self.flight_z
        return True

    def on_cloud(self, msg):
        if not self.ensure_ready():
            return
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z')).reshape(-1, 3)
        xyz = xyz[np.linalg.norm(xyz, axis=1) <= self.max_range]
        if len(xyz) == 0:
            return
        try:
            tf = self.tf_buffer.lookup_transform('odom', msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp),
                                                 timeout=Duration(seconds=0.05))
        except TransformException:
            return
        t, r = tf.transform.translation, tf.transform.rotation
        pts = transform_points(xyz.astype(float), (t.x, t.y, t.z), (r.x, r.y, r.z, r.w))
        # Obstacles : tout ce qui dépasse (altitude de vol - band_below) ; le sol, l'herbe,
        # les voitures et les personnes sous le drone sont ignorés
        keep = pts[:, 2] >= self.flight_z - self.band_below
        pts = pts[keep]
        if len(pts) == 0:
            return
        # Jusqu'où la caméra voyait au-dessus de chaque point (pour savoir si on a vu son sommet)
        dist = np.hypot(pts[:, 0] - t.x, pts[:, 1] - t.y)
        visible_top = t.z + dist * self.tan_half_vfov
        self.grid.add_points(pts[:, :2], pts[:, 2], visible_top)

    # ---------- Où aller ? ----------
    def compute(self, pos, goal):
        """pos, goal : (x, y). Retourne (état, cible (x, y) ou None)."""
        self.ensure_ready()
        g = self.grid
        pos, goal = tuple(pos[:2]), tuple(goal[:2])
        if g is None:
            return LIBRE, goal
        if g.is_blocked(*goal):
            self.detour = []
            return BUT_DANS_OBSTACLE, None
        if g.is_blocked(*pos):
            # Déjà dans la marge de sécurité (vent, personne qui s'approche...) : on raisonne
            # depuis la case libre la plus proche, sinon aucun segment ne serait jamais « libre »
            # et le drone resterait bloqué sur place
            free = g.nearest_free(*pos)
            if free is not None:
                pos = free
        else:
            # Centre de la case : A* part de là ; sinon, au ras d'une marge, la ligne droite
            # « touche » une case de marge que le détour (calculé du centre) ne voit pas
            pos = g.to_xy(*g.to_cell(*pos))
        if g.segment_free(pos, goal):
            self.detour, self.stuck_since = [], None
            return LIBRE, goal
        if not self.detour_valid(pos, goal) and self.now() - self.last_plan > 0.5:
            self.replan(pos, goal)
        # On passe au point de détour suivant dès qu'on le voit en ligne droite
        while self.detour:
            after = self.detour[1] if len(self.detour) > 1 else goal
            if g.segment_free(pos, after) or math.dist(pos, self.detour[0]) < self.detour_radius:
                self.detour.pop(0)
            else:
                break
        if self.detour:
            return DETOUR, self.detour[0]
        if g.segment_free(pos, goal):
            return LIBRE, goal
        if self.stuck_since is None:
            self.stuck_since = self.now()
        return BLOQUE, None

    def stuck_for(self):
        """Depuis combien de secondes aucun chemin n'est trouvé."""
        return 0.0 if self.stuck_since is None else self.now() - self.stuck_since

    def detour_valid(self, pos, goal):
        if not self.detour:
            return False
        pts = [pos] + self.detour + [goal]
        return all(self.grid.segment_free(a, b) for a, b in zip(pts, pts[1:]))

    def replan(self, pos, goal):
        self.last_plan = self.now()
        start, prefix = pos, []
        if self.grid.is_blocked(*start):     # déjà trop près d'un obstacle : on s'en écarte
            free = self.grid.nearest_free(*start)
            if free is None:
                self.detour = []
                return
            start, prefix = free, [free]
        path = self.grid.astar(start, goal)
        if path is None:
            self.detour = []
            self.node.get_logger().warning('Aucun chemin vers le but pour l\'instant',
                                           throttle_duration_sec=3.0)
            return
        self.detour = prefix + self.grid.simplify(path)[1:-1]
        self.stuck_since = None
        self.node.get_logger().info(f'Obstacle sur la route : détour par {len(self.detour)} point(s)',
                                    throttle_duration_sec=1.0)

    # ---------- Sauvegarde / chargement de la carte ----------
    def save_map(self, path=None):
        """Enregistre la carte (et une copie datée). Retourne le chemin, ou None."""
        path = path or self.map_file
        if self.grid is None or not self.grid.occupied().any():
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.grid.save(path)
        dated = path.replace('.npz', f'_{datetime.now():%Y%m%d_%H%M%S}.npz')
        shutil.copy(path, dated)
        return path

    def load_map(self, path=None):
        """Charge une carte enregistrée : les obstacles sont connus dès le décollage.
        La caméra continue de compléter la carte en vol (obstacles nouveaux)."""
        path = path or self.map_file
        if not os.path.exists(path):
            return False
        # On garde le seuil de la carte enregistrée ; seule la marge de sécurité peut changer
        self.grid = ObstacleGrid.load(path, inflation=self.grid_cfg['inflation'])
        self.ensure_ready()            # réglage 2,5D si l'altitude de vol est déjà connue
        return True

    def altitude_ahead(self, pos, goal, distance=8.0, floor=None):
        """Altitude à prendre MAINTENANT : la plus haute altitude requise sur les `distance`
        prochains mètres du chemin prévu (position -> détour -> but). On monte donc avant
        d'arriver sur l'obstacle, et on redescend une fois qu'il est derrière nous."""
        g = self.grid
        floor = self.flight_z if floor is None else floor   # plancher : croisière par défaut
        if g is None or g.req is None:
            return floor
        pts, left = [], distance
        route = self.path(pos, goal)
        for a, b in zip(route, route[1:]):
            d = math.dist(a, b)
            if d < 1e-6:
                continue
            end = b if d <= left else (a[0] + (b[0] - a[0]) * left / d,
                                       a[1] + (b[1] - a[1]) * left / d)
            pts += g.segment_points(a, end)
            left -= d
            if left <= 0:
                break
        return max(floor, g.obstacle_altitude_along(pts or [tuple(pos[:2])]))

    def reset(self):
        self.detour, self.stuck_since = [], None

    def path(self, pos, goal):
        """Chemin prévu (pour l'affichage) : position -> détour -> but."""
        return [tuple(pos[:2])] + list(self.detour) + [tuple(goal[:2])]

    @staticmethod
    def carrot(pos, target, lookahead):
        """Point à `lookahead` mètres vers la cible, jamais plus loin : limite la vitesse."""
        d = math.dist(pos[:2], target[:2])
        if d <= lookahead:
            return tuple(target[:2])
        k = lookahead / d
        return (pos[0] + k * (target[0] - pos[0]), pos[1] + k * (target[1] - pos[1]))

    # ---------- Affichage ----------
    def publish_grid(self):
        if self.grid is None:
            return
        g = self.grid
        msg = OccupancyGrid()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.info.resolution = float(g.res)
        msg.info.width = msg.info.height = g.n
        msg.info.origin.position.x, msg.info.origin.position.y = g.origin
        msg.info.origin.position.z = float(self.flight_z if self.flight_z is not None else 0.0)  # correctif-flight-z
        msg.info.origin.orientation.w = 1.0
        # 100 = obstacle infranchissable, 80 = obstacle qu'on peut survoler (2,5D),
        # 50 = marge de sécurité, 0 = libre
        occ = g.occupied()
        data = np.where(occ & g.blocked, 100,
                        np.where(occ, 80, np.where(g.blocked, 50, 0))).astype(np.int8)
        msg.data = data.ravel().tolist()
        self.grid_pub.publish(msg)
        msg.data = encode_heights(g.top, g.own_occupied()).ravel().tolist()
        self.heights_pub.publish(msg)
