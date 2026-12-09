"""Mission de recherche : balayer une zone, éviter les obstacles, lister les personnes trouvées.

Héritage (chaque étage ajoute une compétence) :
  WaypointMission  : armement, offboard, machine à états, atterrissage, sécurités
  CoverageMission  : calcul des passages de balayage dans un polygone
  SearchMission    : (ici)
      1. carte 2D des obstacles à la hauteur de vol (nuage de profondeur + TF) ;
      2. contournement par A* quand la ligne droite vers le waypoint est bloquée ;
      3. consigne "carotte" quelques mètres devant : vitesse modérée, réévaluée sans cesse ;
      4. cap tourné vers la direction de vol : la caméra regarde là où va le drone ;
      5. bilan des personnes et objets trouvés (object_locator) à l'atterrissage.

Entrées en plus : /drone/depth/points_filtered, TF odom -> camera_link, /drone/objects
Sorties en plus : /drone/obstacles (OccupancyGrid), /drone/search/path (Path) pour RViz
"""

import math
from collections import Counter

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from px4_msgs.msg import TrajectorySetpoint
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray

from drone_basics.control.coverage_mission import CoverageMission
from drone_basics.control.planning import ObstacleGrid, transform_points
from drone_basics.control.waypoint_mission import State, enu_to_ned


class SearchMission(CoverageMission):
    def __init__(self):
        super().__init__(node_name='search_mission')

        # ---------- Paramètres de l'évitement ----------
        P = lambda name, default: self.declare_parameter(name, default).value
        self.band_below = P('obstacle_band_below', 1.5)   # m sous l'altitude de vol
        self.band_above = P('obstacle_band_above', 2.0)   # m au-dessus
        self.max_range = P('obstacle_max_range', 12.0)    # m : au-delà, profondeur trop imprécise
        self.lookahead = P('lookahead', 3.0)              # m : distance de la carotte
        self.detour_radius = P('detour_radius', 0.5)      # m : point de détour atteint
        self.stuck_timeout = P('stuck_timeout', 10.0)     # s bloqué avant d'abandonner un waypoint
        self.grid_cfg = dict(resolution=P('grid_resolution', 0.5),
                             inflation=P('safety_radius', 1.5),
                             min_hits=P('min_hits', 3))

        self.grid = None             # créée quand on connaît le point de départ
        self.detour = []             # points (x, y) du contournement en cours
        self.stuck_since = None
        self.last_plan = -1e9
        self.found = []              # objets confirmés par object_locator

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PointCloud2, '/drone/depth/points_filtered', self.on_cloud, 5)
        self.create_subscription(Detection3DArray, '/drone/objects', self.on_objects, 10)
        # « Transient local » : RViz reçoit la dernière carte même s'il démarre après
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/drone/obstacles', latched)
        self.path_pub = self.create_publisher(Path, '/drone/search/path', 1)
        self.create_timer(1.0, self.publish_grid)

    # ---------- 1. Carte des obstacles ----------
    def flight_z(self):
        return self.home[2] + self.get_parameter('altitude').value

    def on_cloud(self, msg):
        if self.home is None:
            return
        if self.grid is None:
            self.grid = ObstacleGrid(center=self.home[:2], **self.grid_cfg)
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
        # On ne garde que ce qui est à la hauteur de vol : le sol et l'herbe ne sont pas des obstacles
        zf = self.flight_z()
        band = (pts[:, 2] >= zf - self.band_below) & (pts[:, 2] <= zf + self.band_above)
        self.grid.add_points(pts[band, :2])

    # ---------- 2 et 3. Consigne avec contournement ----------
    def publish_target(self):
        if self.state != State.MISSION:
            super().publish_target()         # avant la mission : rester au départ
            return
        goal = self.current_target()
        sp = self.compute_setpoint(goal)
        if sp is None:                       # le waypoint a été abandonné
            return

        # 4. Le cap suit la direction de vol (ENU -> NED : yaw_ned = pi/2 - yaw_enu)
        dx, dy = sp[0] - self.position[0], sp[1] - self.position[1]
        if math.hypot(dx, dy) > 0.8:
            yaw_enu = math.atan2(dy, dx)
            self.yaw_ned = math.atan2(math.cos(yaw_enu), math.sin(yaw_enu))

        msg = TrajectorySetpoint()
        msg.position = [float(c) for c in enu_to_ned(sp)]
        msg.velocity = [math.nan] * 3
        msg.acceleration = [math.nan] * 3
        msg.yaw = float(self.yaw_ned)
        msg.timestamp = self.now_us()
        self.setpoint_pub.publish(msg)
        self.publish_path(goal)

    def compute_setpoint(self, goal):
        pos = self.position
        target = (goal[0], goal[1])
        if self.grid is not None:
            g = self.grid
            if g.is_blocked(*target):
                self.get_logger().warning(
                    f'Waypoint {self.wp_index + 1} dans un obstacle : on passe au suivant')
                self.skip_waypoint()
                return None
            if g.segment_free(pos[:2], target):
                self.detour, self.stuck_since = [], None       # ligne droite libre
            elif not self.detour_valid(pos, target) and self.now_s() - self.last_plan > 0.5:
                self.replan(pos, target)
            # On passe au point de détour suivant dès qu'on le voit en ligne droite
            # (ou qu'on est arrivé sur le point actuel)
            while self.detour:
                after = self.detour[1] if len(self.detour) > 1 else target
                if (g.segment_free(pos[:2], after)
                        or math.dist(pos[:2], self.detour[0]) < self.detour_radius):
                    self.detour.pop(0)
                else:
                    break
            if self.detour:
                target = self.detour[0]
            elif not g.segment_free(pos[:2], target):
                # Aucun chemin : on reste sur place, puis on abandonne ce waypoint
                if self.stuck_since is None:
                    self.stuck_since = self.now_s()
                elif self.now_s() - self.stuck_since > self.stuck_timeout:
                    self.get_logger().warning(f'Bloqué depuis {self.stuck_timeout:.0f} s : '
                                              f'waypoint {self.wp_index + 1} abandonné')
                    self.skip_waypoint()
                    return None
                return (pos[0], pos[1], goal[2])

        # Carotte : un point à `lookahead` mètres vers la cible, jamais plus loin
        d = math.dist(pos[:2], target)
        if d > self.lookahead:
            k = self.lookahead / d
            target = (pos[0] + k * (target[0] - pos[0]), pos[1] + k * (target[1] - pos[1]))
        return (target[0], target[1], goal[2])

    def detour_valid(self, pos, goal):
        if not self.detour:
            return False
        pts = [pos[:2]] + self.detour + [goal]
        return all(self.grid.segment_free(a, b) for a, b in zip(pts, pts[1:]))

    def replan(self, pos, goal):
        self.last_plan = self.now_s()
        start, prefix = pos[:2], []
        if self.grid.is_blocked(*start):     # déjà trop près d'un obstacle : on s'en écarte
            free = self.grid.nearest_free(*start)
            if free is None:
                self.detour = []
                return
            start, prefix = free, [free]
        path = self.grid.astar(start, goal)
        if path is None:
            self.detour = []
            self.get_logger().warning('Aucun chemin vers le waypoint pour l\'instant',
                                      throttle_duration_sec=3.0)
            return
        self.detour = prefix + self.grid.simplify(path)[1:-1]
        self.stuck_since = None
        self.get_logger().info(f'Obstacle sur la route : détour par {len(self.detour)} point(s)')

    def skip_waypoint(self):
        self.detour, self.stuck_since, self.reached_since = [], None, None
        self.wp_index += 1
        if self.wp_index >= len(self.waypoints):
            self.land()

    # ---------- 5. Bilan de la recherche ----------
    def on_objects(self, msg):
        self.found = [(d.results[0].hypothesis.class_id, d.id,
                       d.bbox.center.position.x, d.bbox.center.position.y)
                      for d in msg.detections if d.results]

    def land(self):
        if self.state not in (State.LANDING, State.DONE):
            counts = Counter(c for c, *_ in self.found)
            resume = ', '.join(f'{n} {c}' for c, n in counts.items()) or 'rien'
            self.get_logger().info(f'===== Fin de la recherche : {resume} =====')
            for cls, ident, x, y in self.found:
                self.get_logger().info(f'   {ident:12s} en x={x:6.1f}  y={y:6.1f}')
        super().land()

    # ---------- Affichage RViz ----------
    def publish_grid(self):
        if self.grid is None:
            return
        g = self.grid
        msg = OccupancyGrid()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(g.res)
        msg.info.width = msg.info.height = g.n
        msg.info.origin.position.x, msg.info.origin.position.y = g.origin
        msg.info.origin.position.z = float(self.flight_z())
        msg.info.origin.orientation.w = 1.0
        # 100 = obstacle vu, 50 = marge de sécurité, 0 = libre
        data = np.where(g.occupied(), 100, np.where(g.blocked, 50, 0)).astype(np.int8)
        msg.data = data.ravel().tolist()
        self.grid_pub.publish(msg)

    def publish_path(self, goal):
        msg = Path()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in [self.position[:2]] + self.detour + [goal[:2]]:
            p = PoseStamped()
            p.header = msg.header
            p.pose.position.x, p.pose.position.y = float(x), float(y)
            p.pose.position.z = float(goal[2])
            p.pose.orientation.w = 1.0
            msg.poses.append(p)
        self.path_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SearchMission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
