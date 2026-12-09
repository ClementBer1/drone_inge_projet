"""Station au sol : reconstruit LA carte de la zone à partir de ce que les drones envoient.

N'écoute que ce qui arrive par la radio (espace de noms /sol) :
  uav_n/drone/gps, uav_n/drone/odom     -> origine GPS du repère de chaque drone
  uav_n/drone/obstacles                 -> carte d'obstacles du drone (son repère)
  uav_n/mission/explored                -> zones vues par sa caméra (son repère)
Publie, dans le repère commun « monde » (origine = départ du premier drone) :
  carte/obstacles  (nav_msgs/OccupancyGrid)  100/80 obstacle, 50 marge, 0 libre, -1 inconnu
  carte/exploree   (nav_msgs/OccupancyGrid)  0 = vu par au moins un drone, -1 = jamais vu
  flotte/origines  (std_msgs/String, JSON)   {"ref": [lat, lon],
                                              "drones": {"uav_1": [x, y] ou null, ...},
                                              "antenne": [x, y] ou null}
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
                                 ('explored', 'mission/explored')):
                self.create_subscription(
                    OccupancyGrid, f'{d}/{topic}',
                    lambda m, d=d, layer=layer: self.grids[d].__setitem__(layer, m), latched)
        self.create_subscription(NavSatFix, 'radio/antenne', self.on_antenna, latched)
        self.pub_obstacles = self.create_publisher(OccupancyGrid, 'carte/obstacles', latched)
        self.pub_explored = self.create_publisher(OccupancyGrid, 'carte/exploree', latched)
        self.pub_origins = self.create_publisher(String, 'flotte/origines', latched)
        self.create_timer(2.0, self.fuse)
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
                                 (self.explored, 'explored', self.pub_explored)):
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
            if n:
                pub.publish(self.to_msg(grid))

    def to_msg(self, grid):
        msg = OccupancyGrid()
        msg.header.frame_id = 'monde'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = grid.res
        msg.info.width = msg.info.height = grid.n
        msg.info.origin.position.x, msg.info.origin.position.y = grid.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', grid.data.astype(np.int8).tobytes())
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
