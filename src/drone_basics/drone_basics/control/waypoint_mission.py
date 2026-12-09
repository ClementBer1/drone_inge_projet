"""Mission autonome : décoller, suivre une liste de waypoints, revenir, atterrir.

Entrées : /drone/odom                  (nav_msgs/Odometry, ENU)   -> où est le drone
          /fmu/out/vehicle_status_v5   (px4_msgs/VehicleStatus)   -> armé ? mode offboard ?
Sorties : /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint,
          /fmu/in/vehicle_command_v1                               -> ordres envoyés à PX4

Les waypoints sont donnés en mètres, dans le repère ROS (x Est, y Nord, z Haut),
par rapport au point de départ du drone.

Toutes les missions héritent de cette classe. Elles publient donc toutes, sans rien
ajouter, les informations affichées par la carte 2D (mission_map) :
    mission/status  (std_msgs/String)            état et waypoint en cours
    mission/plan    (nav_msgs/Path)              trajectoire prévue (tous les waypoints)
    mission/path    (nav_msgs/Path)              chemin en cours : drone -> ... -> waypoint
    mission/zone    (geometry_msgs/PolygonStamped) zone de la mission, si elle en a une
    mission/target  (geometry_msgs/PointStamped)  cible suivie, si la mission en a une
Noms relatifs : avec un namespace (essaim), ils deviennent /drone_1/mission/... etc.
"""

import math
from enum import Enum

import rclpy
from rclpy.executors import SingleThreadedExecutor
from geometry_msgs.msg import Point32, PointStamped, PolygonStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus

from drone_basics.common.px4_utils import PX4_QOS


class State(Enum):
    WAIT_ODOM = 'attente de la position'
    PREPARE = 'préparation (envoi des premières consignes)'
    ARMING = 'armement et passage en offboard'
    MISSION = 'mission en cours'
    LANDING = 'atterrissage'
    DONE = 'mission terminée'


def enu_to_ned(v):
    """Position ROS (Est, Nord, Haut) -> position PX4 (Nord, Est, Bas)."""
    return (v[1], v[0], -v[2])


def yaw_from_quaternion(q):
    """Angle de lacet (rad) à partir d'un geometry_msgs/Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class WaypointMission(Node):
    def __init__(self, node_name='waypoint_mission'):
        super().__init__(node_name)

        # ---------- Paramètres de la mission ----------
        # Par défaut : un carré de 5 m de côté, à 5 m de haut, puis retour au départ
        self.declare_parameter('waypoints', [0.0, 0.0, 5.0,
                                             5.0, 0.0, 5.0,
                                             5.0, 5.0, 5.0,
                                             0.0, 5.0, 5.0,
                                             0.0, 0.0, 5.0])
        self.declare_parameter('acceptance_radius', 0.5)  # m : distance pour valider un point
        self.declare_parameter('hold_time', 1.0)          # s : temps à rester sur chaque point
        self.declare_parameter('status_topic', '/fmu/out/vehicle_status_v5')
        self.declare_parameter('command_topic', '/fmu/in/vehicle_command_v1')
        # Identifiant MAVLink du drone visé (instance PX4 n -> n + 1), utile en essaim
        self.declare_parameter('target_system', 1)

        flat = list(self.get_parameter('waypoints').value)
        if len(flat) % 3 != 0 or not flat:
            raise ValueError('waypoints doit contenir des triplets x, y, z')
        self.waypoints = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
        self.radius = self.get_parameter('acceptance_radius').value
        self.hold_time = self.get_parameter('hold_time').value
        self.target_system = int(self.get_parameter('target_system').value)
        self.zone = None            # contour [(x, y), ...] relatif au départ, si la mission en a un

        # ---------- Mémoire du nœud ----------
        self.state = State.WAIT_ODOM
        self.position = None        # position actuelle (ENU)
        self.last_odom_time = None
        self.home = None            # position de départ (ENU)
        self.yaw_ned = 0.0          # cap gardé pendant toute la mission
        self.armed = False
        self.offboard = False
        self.status_received = False
        self.counter = 0            # nombre de cycles dans l'état actuel
        self.wp_index = 0
        self.reached_since = None   # instant où le waypoint a été atteint
        self.finished = False       # True : le nœud peut s'arrêter

        # ---------- Communication ----------
        self.create_subscription(Odometry, '/drone/odom', self.on_odom, 10)
        self.create_subscription(VehicleStatus, self.get_parameter('status_topic').value,
                                 self.on_status, PX4_QOS)
        self.mode_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', PX4_QOS)
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', PX4_QOS)
        self.command_pub = self.create_publisher(
            VehicleCommand, self.get_parameter('command_topic').value, PX4_QOS)

        # Informations pour la carte 2D (et tout autre outil de suivi)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, 'mission/status', latched)
        self.plan_pub = self.create_publisher(Path, 'mission/plan', latched)
        self.zone_pub = self.create_publisher(PolygonStamped, 'mission/zone', latched)
        self.path_pub = self.create_publisher(Path, 'mission/path', 1)
        self.target_pub = self.create_publisher(PointStamped, 'mission/target', 1)

        self.create_timer(0.1, self.loop)   # 10 fois par seconde
        self.create_timer(1.0, self.publish_mission_info)
        self.get_logger().info(f'Mission chargée : {len(self.waypoints)} waypoints')

    # ---------- Réception des données ----------
    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.position = (p.x, p.y, p.z)
        self.last_odom_time = self.now_s()
        if self.home is None:
            self.home = self.position
            # On garde le cap de départ, converti du repère ENU vers NED
            yaw_enu = yaw_from_quaternion(msg.pose.pose.orientation)
            self.yaw_ned = math.atan2(math.cos(yaw_enu), math.sin(yaw_enu))

    def on_status(self, msg):
        self.status_received = True
        self.armed = msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        self.offboard = msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

    # ---------- La boucle principale : une machine à états ----------
    def loop(self):
        self.counter += 1

        if self.state == State.WAIT_ODOM:
            if self.home is not None:
                self.set_state(State.PREPARE)
            return

        # Sécurité : sans position récente, on ne pilote pas à l'aveugle
        if self.state in (State.PREPARE, State.ARMING, State.MISSION):
            if self.now_s() - self.last_odom_time > 1.0:
                self.get_logger().error('Position perdue depuis 1 s : atterrissage')
                self.land()
                return

        if self.state in (State.PREPARE, State.ARMING, State.MISSION):
            self.publish_heartbeat()
            self.publish_target()

        if self.state == State.PREPARE:
            # PX4 exige de recevoir des consignes AVANT de passer en offboard
            if self.counter >= 10:
                self.set_state(State.ARMING)

        elif self.state == State.ARMING:
            if self.armed and self.offboard:
                self.set_state(State.MISSION)
            elif self.counter % 10 == 1:   # on renvoie les ordres toutes les secondes
                self.send_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            if self.counter == 30 and not self.status_received:
                self.get_logger().warn(
                    'Aucun VehicleStatus reçu : vérifier le paramètre status_topic '
                    '(ros2 topic list | grep vehicle_status)')

        elif self.state == State.MISSION:
            self.publish_mission_path()
            self.follow_waypoints()

        elif self.state == State.LANDING:
            if self.status_received and not self.armed:
                self.set_state(State.DONE)

        elif self.state == State.DONE:
            # On laisse 2 s aux derniers messages, puis le nœud s'arrête :
            # une mission terminée ne doit plus rien publier
            if self.counter == 20:
                self.get_logger().info('Mission terminée : arrêt du nœud')
                self.finished = True

    def follow_waypoints(self):
        target = self.current_target()
        dist = math.dist(self.position, target)

        if dist > self.radius:
            self.reached_since = None
            return

        if self.reached_since is None:
            self.reached_since = self.now_s()
            self.get_logger().info(
                f'Waypoint {self.wp_index + 1}/{len(self.waypoints)} atteint')
        elif self.now_s() - self.reached_since >= self.hold_time:
            self.wp_index += 1
            self.reached_since = None
            self.publish_status()
            if self.wp_index >= len(self.waypoints):
                self.land()

    # ---------- Envoi des ordres à PX4 ----------
    def current_target(self):
        """Waypoint actuel, en coordonnées absolues ENU."""
        wp = self.waypoints[min(self.wp_index, len(self.waypoints) - 1)]
        return (self.home[0] + wp[0], self.home[1] + wp[1], self.home[2] + wp[2])

    def publish_heartbeat(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.timestamp = self.now_us()
        self.mode_pub.publish(msg)

    def publish_target(self):
        # Avant la mission, on demande au drone de rester au point de départ
        target = self.current_target() if self.state == State.MISSION else self.home
        self.send_setpoint(target, self.yaw_ned)

    def send_setpoint(self, position_enu, yaw_ned):
        """Envoie à PX4 une consigne de position (ENU, absolue) et de cap (NED, rad)."""
        msg = TrajectorySetpoint()
        msg.position = [float(c) for c in enu_to_ned(position_enu)]
        msg.velocity = [math.nan] * 3       # NaN : PX4 calcule lui-même la vitesse
        msg.acceleration = [math.nan] * 3
        msg.yaw = float(yaw_ned)
        msg.timestamp = self.now_us()
        self.setpoint_pub.publish(msg)

    @staticmethod
    def yaw_ned_towards(dx, dy):
        """Cap NED (rad) pour regarder dans la direction (dx Est, dy Nord)."""
        yaw_enu = math.atan2(dy, dx)
        return math.atan2(math.cos(yaw_enu), math.sin(yaw_enu))

    def land(self):
        self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.set_state(State.LANDING)

    def send_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = self.target_system
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = self.now_us()
        self.command_pub.publish(msg)

    # ---------- Informations de suivi (carte 2D) ----------
    def mission_path(self):
        """Chemin prévu à court terme, en points (x, y) absolus.
        Par défaut : tout droit vers le waypoint. Les missions qui contournent
        des obstacles redéfinissent cette méthode."""
        return [self.position[:2], self.current_target()[:2]]

    def publish_mission_path(self):
        msg = Path()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        z = self.current_target()[2]
        for x, y in self.mission_path():
            msg.poses.append(self.make_pose(msg.header, x, y, z))
        self.path_pub.publish(msg)

    def publish_status(self):
        n = len(self.waypoints)
        self.status_pub.publish(String(
            data=f'{self.state.name} | waypoint {min(self.wp_index + 1, n)}/{n}'))

    def publish_mission_info(self):
        """Trajectoire prévue, zone et état, une fois par seconde."""
        self.publish_status()
        if self.home is None:
            return
        hx, hy, hz = self.home
        plan = Path()
        plan.header.frame_id = 'odom'
        plan.header.stamp = self.get_clock().now().to_msg()
        for x, y, z in self.waypoints:
            plan.poses.append(self.make_pose(plan.header, hx + x, hy + y, hz + z))
        self.plan_pub.publish(plan)
        if self.zone:
            zone = PolygonStamped()
            zone.header = plan.header
            for x, y in self.zone:
                zone.polygon.points.append(Point32(x=float(hx + x), y=float(hy + y), z=float(hz)))
            self.zone_pub.publish(zone)

    def publish_mission_target(self, x, y, z):
        """Pour les missions qui suivent quelque chose : position de la cible."""
        msg = PointStamped()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.point.x, msg.point.y, msg.point.z = float(x), float(y), float(z)
        self.target_pub.publish(msg)

    @staticmethod
    def make_pose(header, x, y, z):
        p = PoseStamped()
        p.header = header
        p.pose.position.x, p.pose.position.y, p.pose.position.z = float(x), float(y), float(z)
        p.pose.orientation.w = 1.0
        return p

    # ---------- Outils ----------
    def set_state(self, state):
        self.get_logger().info(f'État : {self.state.value} -> {state.value}')
        self.state = state
        self.counter = 0
        self.publish_status()

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)


def run_mission(mission_class, args=None):
    """Lance une mission et rend la main quand elle est terminée (ou sur Ctrl+C).
    Toutes les missions utilisent cette fonction dans leur main()."""
    rclpy.init(args=args)
    node = mission_class()
    # Une seule boucle de traitement ROS, créée une fois (bien plus rapide que
    # rclpy.spin_once(node), qui l'ajoute puis la retire à chaque tour)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while rclpy.ok() and not node.finished:
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


def main(args=None):
    run_mission(WaypointMission, args)


if __name__ == '__main__':
    main()
