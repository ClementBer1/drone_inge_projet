"""Liaison radio simulée entre les drones et la station au sol : le SEUL passage entre les deux.

À bord, chaque drone publie sous /uav_n/... ; la station au sol n'écoute que /sol/... .
Ce nœud recopie, à travers un modèle de radio (link_model.py : portée, pertes, débit,
délai), une liste choisie de topics :
  descente (drone -> sol) : /uav_n/<topic>  ->  /sol/uav_n/<topic>   (télémesure, cartes)
  montée   (sol -> drone) : /sol/uav_n/<topic>  ->  /uav_n/<topic>   (ordres, cartes de
                                                                       la flotte)
La distance drone - antenne vient du GPS du drone (c'est la « physique » de la simulation).

Sorties de la radio elle-même :
  /uav_n/radio/sol         (std_msgs/Header)  à chaque message reçu du sol : le drone sait
                           ainsi si la liaison est vivante (balise du sol toutes les 0,5 s)
  /sol/uav_n/radio/etat    (std_msgs/String, JSON) qualité, pertes, débit, file d'attente
  /sol/radio/antenne       (sensor_msgs/NavSatFix) position de l'antenne de la station

Réglages : config/radio.yaml.
"""

import heapq
import itertools
import math
import json
import zlib

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import serialize_message
from rosidl_runtime_py.utilities import get_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Header, String

from drone_basics.comm.link_model import Link, distance_m

DOWN, UP = 'descente', 'montee'

# (sens, topic, type, période d'envoi en s (0 = chaque message), options)
# options : latched = gardé pour les abonnés tardifs ; compress = compressé avant l'envoi
#           (cartes) ; essential = jamais abandonné quand la radio sature ;
#           repeat = renvoyé à chaque période même s'il n'a pas changé
CHANNELS = [
    (DOWN, 'drone/odom', 'nav_msgs/msg/Odometry', 0.2, {'essential': True}),
    (DOWN, 'drone/gps', 'sensor_msgs/msg/NavSatFix', 1.0, {'essential': True}),
    (DOWN, 'drone/battery', 'sensor_msgs/msg/BatteryState', 2.0, {'essential': True}),
    (DOWN, 'mission/status', 'std_msgs/msg/String', 0.5, {'essential': True, 'latched': True}),
    (DOWN, 'mission/path', 'nav_msgs/msg/Path', 1.0, {}),
    (DOWN, 'mission/plan', 'nav_msgs/msg/Path', 5.0, {'latched': True}),
    (DOWN, 'mission/zone', 'geometry_msgs/msg/PolygonStamped', 5.0, {'latched': True}),
    (DOWN, 'drone/obstacles', 'nav_msgs/msg/OccupancyGrid', 3.0,
     {'latched': True, 'compress': True}),
    (DOWN, 'mission/explored', 'nav_msgs/msg/OccupancyGrid', 3.0,
     {'latched': True, 'compress': True}),
    (DOWN, 'drone/obstacles_hauteur', 'nav_msgs/msg/OccupancyGrid', 3.0,
     {'latched': True, 'compress': True}),
    (DOWN, 'drone/objects', 'vision_msgs/msg/Detection3DArray', 2.0, {}),
    (UP, 'mission/request', 'std_msgs/msg/String', 0.0, {'essential': True}),
    (UP, 'mission/command', 'std_msgs/msg/String', 0.0, {'essential': True}),
    (UP, 'mission/pois', 'nav_msgs/msg/Path', 5.0, {'latched': True, 'repeat': True}),
    # Cartes de la flotte renvoyées par la base, autour de chaque drone (fusion_carte.py)
    (UP, 'carte/partagee', 'nav_msgs/msg/OccupancyGrid', 5.0,
     {'latched': True, 'compress': True}),
    (UP, 'carte/vue_partagee', 'nav_msgs/msg/OccupancyGrid', 5.0,
     {'latched': True, 'compress': True}),
]
BEACON_PERIOD = 0.5     # s : balise du sol vers chaque drone
BEACON_SIZE = 24        # octets


class Channel:
    def __init__(self, node, drone, direction, topic, type_name, period, opts):
        self.node, self.drone, self.direction = node, drone, direction
        self.topic, self.period, self.opts = topic, period, opts
        self.msg_type = get_message(type_name)
        drone_side, ground_side = f'/{drone}/{topic}', f'/sol/{drone}/{topic}'
        src, dst = (drone_side, ground_side) if direction == DOWN else (ground_side, drone_side)
        out_qos = (QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                   if opts.get('latched') else 10)
        self.pub = node.create_publisher(self.msg_type, dst, out_qos)
        node.create_subscription(self.msg_type, src, self.on_msg, 10)
        self.latest, self.fresh, self.next_send = None, False, 0.0

    def on_msg(self, msg):
        if self.period <= 0.0:
            self.node.transmit(self, msg)          # chaque ordre est envoyé
        else:
            self.latest, self.fresh = msg, True    # sinon : le plus récent, à chaque période

    def tick(self, now):
        if self.period <= 0.0 or self.latest is None or now < self.next_send:
            return
        if self.fresh or self.opts.get('repeat'):
            self.node.transmit(self, self.latest)
            self.fresh = False
            self.next_send = now + self.period

    def size(self, msg):
        raw = serialize_message(msg)
        return len(zlib.compress(raw, 1)) if self.opts.get('compress') else len(raw)


class RadioLink(Node):
    def __init__(self):
        super().__init__('radio')
        P = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.drones = [d.strip() for d in P('drones', 'uav_1,uav_2,uav_3').split(',') if d.strip()]
        self.antenna = (float(P('antenna_lat', 0.0)), float(P('antenna_lon', 0.0)))
        if self.antenna == (0.0, 0.0):
            self.antenna = None          # au premier GPS du premier drone (au décollage)
        cfg = dict(range_m=P('range_m', 300.0), base_loss=P('base_loss', 0.01),
                   loss_exponent=P('loss_exponent', 4.0), latency=P('latency', 0.08),
                   jitter=P('jitter', 0.04), max_backlog=P('max_backlog', 2.0))
        down_rate = 1000.0 * P('down_kbytes_s', 64.0)
        up_rate = 1000.0 * P('up_kbytes_s', 16.0)

        self.links, self.channels, self.gps = {}, [], {}
        # Repli sans GPS : position = départ déclaré (alignés tous les depart_espacement_m,
        # comme scripts/lancer_essaim_px4.sh) + odométrie ; antenne au départ du drone 1
        spacing = float(P('depart_espacement_m', 4.0))
        self.starts = {d: (0.0, spacing * i) for i, d in enumerate(self.drones)}
        self.odom = {}
        self.warned_no_gps = False
        self.queue, self.order = [], itertools.count()
        self.beacon_pubs = {}
        self.state_pubs = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for d in self.drones:
            self.links[(d, DOWN)] = Link(rate_bytes=down_rate, **cfg)
            self.links[(d, UP)] = Link(rate_bytes=up_rate, **cfg)
            for direction, topic, type_name, period, opts in CHANNELS:
                self.channels.append(Channel(self, d, direction, topic, type_name, period, opts))
            self.create_subscription(NavSatFix, f'/{d}/drone/gps',
                                     lambda msg, d=d: self.on_gps(d, msg), 10)
            self.create_subscription(Odometry, f'/{d}/drone/odom',
                                     lambda msg, d=d: self.on_odom(d, msg), 10)
            self.beacon_pubs[d] = self.create_publisher(Header, f'/{d}/radio/sol', 10)
            self.state_pubs[d] = self.create_publisher(String, f'/sol/{d}/radio/etat', 10)
        self.antenna_pub = self.create_publisher(NavSatFix, '/sol/radio/antenne', latched)

        self.create_timer(0.02, self.loop)
        self.create_timer(BEACON_PERIOD, self.send_beacons)
        self.create_timer(1.0, self.publish_states)
        self.get_logger().info(
            f'Radio prête : {len(self.drones)} drone(s), portée {cfg["range_m"]:.0f} m, '
            f'descente {down_rate / 1000:.0f} ko/s, montée {up_rate / 1000:.0f} ko/s par drone')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------- Distance drone - antenne ----------
    def on_gps(self, drone, msg):
        # En simulation le « fix » peut rester faux alors que la position est bonne :
        # on ne rejette que les positions absentes
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)) or \
                (msg.latitude == 0.0 and msg.longitude == 0.0):
            return
        self.gps[drone] = (msg.latitude, msg.longitude)
        if self.antenna is None and drone == self.drones[0]:
            self.antenna = (msg.latitude, msg.longitude)
            self.get_logger().info(f'Antenne de la station placée au départ de {drone} : '
                                   f'{self.antenna[0]:.6f}, {self.antenna[1]:.6f}')
        if self.antenna is not None:
            fix = NavSatFix()
            fix.header.frame_id = 'antenne'
            fix.latitude, fix.longitude = self.antenna
            self.antenna_pub.publish(fix)

    def on_odom(self, drone, msg):
        p = msg.pose.pose.position
        self.odom[drone] = (p.x, p.y)

    def distance(self, drone):
        if self.antenna is not None and drone in self.gps:
            return distance_m(*self.antenna, *self.gps[drone])
        if drone in self.odom:
            if not self.warned_no_gps:
                self.warned_no_gps = True
                self.get_logger().warning('GPS des drones pas reçu : distance à l\'antenne '
                                          'estimée par le départ déclaré + l\'odométrie')
            sx, sy = self.starts[drone]
            x, y = self.odom[drone]
            return math.hypot(sx + x, sy + y)
        return None

    # ---------- Envoi et réception ----------
    def transmit(self, channel, msg):
        link = self.links[(channel.drone, channel.direction)]
        now = self.now()
        arrival = link.send(now, channel.size(msg), self.distance(channel.drone),
                            channel.opts.get('essential', False))
        if arrival is not None:
            heapq.heappush(self.queue, (arrival, next(self.order), channel, msg))

    def send_beacons(self):
        now = self.now()
        for d in self.drones:
            arrival = self.links[(d, UP)].send(now, BEACON_SIZE, self.distance(d), True)
            if arrival is not None:
                heapq.heappush(self.queue, (arrival, next(self.order), d, None))

    def loop(self):
        now = self.now()
        for ch in self.channels:
            ch.tick(now)
        while self.queue and self.queue[0][0] <= now:
            _, _, what, msg = heapq.heappop(self.queue)
            if msg is None:                                  # balise du sol
                self.signal_ground(what)
            else:
                what.pub.publish(msg)
                if what.direction == UP:
                    self.signal_ground(what.drone)

    def signal_ground(self, drone):
        h = Header()
        h.stamp = self.get_clock().now().to_msg()
        h.frame_id = 'sol'
        self.beacon_pubs[drone].publish(h)

    # ---------- État des liaisons, vu du sol ----------
    def publish_states(self):
        now = self.now()
        for d in self.drones:
            dist = self.distance(d)
            down, up = self.links[(d, DOWN)], self.links[(d, UP)]
            s = down.stats(now)
            state = {
                'qualite': round(down.quality(dist), 3),
                'pertes': round(s['pertes'], 3),
                'debit_ko_s': round(s['debit_ko_s'], 2),
                'file_s': round(s['file_s'], 2),
                'satures': s['satures'],
                'montee_pertes': round(up.stats(now)['pertes'], 3),
                'portee_m': down.range_m,
            }
            self.state_pubs[d].publish(String(data=json.dumps(state)))


def main(args=None):
    rclpy.init(args=args)
    node = RadioLink()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
