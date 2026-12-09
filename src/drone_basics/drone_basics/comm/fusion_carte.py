"""Station au sol : reconstruit LA carte de la zone à partir de ce que les drones envoient.

N'écoute que ce qui arrive par la radio (espace de noms /sol) :
  uav_n/drone/gps, uav_n/drone/odom     -> origine GPS du repère de chaque drone
  uav_n/drone/obstacles                 -> carte d'obstacles du drone (son repère)
  uav_n/mission/explored                -> zones vues par sa caméra (son repère)
  uav_n/drone/obstacles_hauteur         -> ses obstacles avec leur hauteur (comm/codes.py)
Publie, dans le repère commun « monde » (origine = départ du premier drone) :
  carte/obstacles  (nav_msgs/OccupancyGrid)  100/80 obstacle, 50 marge, 0 libre, -1 inconnu
  carte/exploree   (nav_msgs/OccupancyGrid)  0 = vu par au moins un drone, -1 = jamais vu
  flotte/origines  (std_msgs/String, JSON)   {"ref": [lat, lon],
                                              "drones": {"uav_1": [x, y] ou null, ...},
                                              "antenne": [x, y] ou null}
Renvoie à chaque drone, toutes les 5 s, ce qui lui est utile : la carte de TOUTE la flotte
dans un carré de share_size_m autour de lui, dans SON repère (passe par la radio) :
  uav_n/carte/partagee      obstacles et leur hauteur (pour les éviter)
  uav_n/carte/vue_partagee  zones déjà vues (pour ne pas les refouiller)
Une carte qui n'arrive plus (drone hors de portée) reste dans la fusion telle qu'elle
a été reçue la dernière fois.
"""

import array
import json
import math

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

from drone_basics.comm.fusion import FusedGrid, OriginEstimator, offset_in_world
from drone_basics.comm.link_model import gps_to_xy


def grid_array(msg):
    return np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)


class MapFusion(Node):
    def __init__(self):
        super().__init__('fusion_carte')
        P = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.drones = [d.strip() for d in P('drones', 'uav_1,uav_2,uav_3').split(',') if d.strip()]
        size = float(P('size_m', 300.0))
        self.obstacles = FusedGrid(size, float(P('obstacle_resolution', 0.5)))
        self.explored = FusedGrid(size, float(P('explored_resolution', 1.0)))
        self.heights = FusedGrid(size, float(P('obstacle_resolution', 0.5)))
        self.share_size = float(P('share_size_m', 100.0))

        self.estimators = {d: OriginEstimator() for d in self.drones}
        self.local = {}                   # drone -> (x, y, vitesse) : dernière odométrie reçue
        self.grids = {d: {} for d in self.drones}   # drone -> {'obstacles': msg, ...}
        self.antenna = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for d in self.drones:
            self.create_subscription(Odometry, f'{d}/drone/odom',
                                     lambda m, d=d: self.on_odom(d, m), 10)
            self.create_subscription(NavSatFix, f'{d}/drone/gps',
                                     lambda m, d=d: self.on_gps(d, m), 10)
            for layer, topic in (('obstacles', 'drone/obstacles'),
                                 ('explored', 'mission/explored'),
                                 ('heights', 'drone/obstacles_hauteur')):
                self.create_subscription(
                    OccupancyGrid, f'{d}/{topic}',
                    lambda m, d=d, layer=layer: self.grids[d].__setitem__(layer, m), latched)
        self.create_subscription(NavSatFix, 'radio/antenne', self.on_antenna, latched)
        self.pub_obstacles = self.create_publisher(OccupancyGrid, 'carte/obstacles', latched)
        self.pub_explored = self.create_publisher(OccupancyGrid, 'carte/exploree', latched)
        self.pub_origins = self.create_publisher(String, 'flotte/origines', latched)
        self.share_pubs = {d: (self.create_publisher(OccupancyGrid, f'{d}/carte/partagee', latched),
                               self.create_publisher(OccupancyGrid, f'{d}/carte/vue_partagee',
                                                     latched))
                           for d in self.drones}
        self.create_timer(2.0, self.fuse)
        self.create_timer(5.0, self.share)
        self.create_timer(1.0, self.publish_origins)
        self.get_logger().info(f'Fusion des cartes prête : {", ".join(self.drones)}')

    # ---------- Où est le repère de chaque drone ? ----------
    def on_odom(self, d, msg):
        p, v = msg.pose.pose.position, msg.twist.twist.linear
        self.local[d] = (p.x, p.y, math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))

    def on_gps(self, d, msg):
        if msg.status.status < 0 or d not in self.local:
            return
        x, y, speed = self.local[d]
        self.estimators[d].add(msg.latitude, msg.longitude, (x, y), speed)

    def on_antenna(self, msg):
        self.antenna = (msg.latitude, msg.longitude)

    def reference(self):
        return self.estimators[self.drones[0]].origin()

    def offsets(self):
        """Décalage (m) du repère de chaque drone dans le repère monde (None si inconnu)."""
        ref = self.reference()
        out = {}
        for d in self.drones:
            o = self.estimators[d].origin()
            out[d] = offset_in_world(o, ref) if (ref and o) else None
        return out

    def publish_origins(self):
        ref = self.reference()
        ant = gps_to_xy(*self.antenna, *ref) if (ref and self.antenna) else None
        data = {'ref': list(ref) if ref else None,
                'drones': {d: (list(o) if o else None) for d, o in self.offsets().items()},
                'antenne': list(ant) if ant else None}
        self.pub_origins.publish(String(data=json.dumps(data)))

    # ---------- Assemblage des cartes ----------
    def fuse(self):
        offsets = self.offsets()
        for grid, layer, pub in ((self.obstacles, 'obstacles', self.pub_obstacles),
                                 (self.explored, 'explored', self.pub_explored),
                                 (self.heights, 'heights', None)):
            grid.clear()
            n = 0
            for d in self.drones:
                msg = self.grids[d].get(layer)
                if msg is None or offsets[d] is None:
                    continue
                o = msg.info.origin.position
                try:
                    n += grid.paste_max(grid_array(msg), (o.x, o.y), msg.info.resolution,
                                        offsets[d])
                except ValueError as e:
                    self.get_logger().warning(f'{d} / {layer} : {e}', throttle_duration_sec=10.0)
            if n and pub is not None:
                pub.publish(self.to_msg(grid.data, grid.origin, grid.res))

    # ---------- Renvoi aux drones de ce qui leur est utile ----------
    def share(self):
        offsets = self.offsets()
        for d in self.drones:
            off = offsets[d]
            if off is None or d not in self.local:
                continue
            x, y, _ = self.local[d]
            center = (x + off[0], y + off[1])                 # position du drone dans le monde
            for grid, pub in zip((self.heights, self.explored), self.share_pubs[d]):
                part = grid.crop(center, self.share_size)
                if part is None or not np.any(part[0] >= 0):
                    continue
                data, origin = part
                local_origin = (origin[0] - off[0], origin[1] - off[1])   # repère du drone
                pub.publish(self.to_msg(data, local_origin, grid.res, frame='odom'))

    def to_msg(self, data, origin, res, frame='monde'):
        msg = OccupancyGrid()
        msg.header.frame_id = frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = res
        msg.info.height, msg.info.width = data.shape
        msg.info.origin.position.x, msg.info.origin.position.y = origin
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', data.astype(np.int8).tobytes())
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = MapFusion()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
