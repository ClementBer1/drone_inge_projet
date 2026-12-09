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
                                              "antenne": [x, y] ou null,
                                              "source": {"uav_1": "gps" ou "depart"}}
Renvoie à chaque drone, toutes les 5 s, ce qui lui est utile : la carte de TOUTE la flotte
dans un carré de share_size_m autour de lui, dans SON repère (passe par la radio) :
  uav_n/carte/partagee      obstacles et leur hauteur (pour les éviter)
  uav_n/carte/vue_partagee  zones déjà vues (pour ne pas les refouiller)
Si le GPS d'un drone n'est pas exploitable, son repère est placé à sa position de départ
déclarée (comme un opérateur qui sait où il a posé ses drones) : par défaut, alignés vers
le nord tous les depart_espacement_m (4 m, comme scripts/lancer_essaim_px4.sh).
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
        obstacle_res = float(P('obstacle_resolution', 0.5))   # déclaré UNE fois (ROS l'exige)
        self.obstacles = FusedGrid(size, obstacle_res)
        self.explored = FusedGrid(size, float(P('explored_resolution', 1.0)))
        self.heights = FusedGrid(size, obstacle_res)
        self.share_size = float(P('share_size_m', 100.0))
        spacing = float(P('depart_espacement_m', 4.0))
        # Départs déclarés « x,y;x,y;... » (m, dans le repère du drone 1) ; vide = alignés
        starts = [c for c in str(P('departs', '')).split(';') if c.strip()]
        self.starts = {}
        for i, d in enumerate(self.drones):
            try:
                x, y = (float(v) for v in starts[i].split(','))
            except (IndexError, ValueError):
                x, y = 0.0, spacing * i
            self.starts[d] = (x, y)
        self.diag = {d: {'gps': 0, 'sans_fix': 0, 'odom': 0, 'vitesse': None}
                     for d in self.drones}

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
        for period, job in ((2.0, self.fuse), (5.0, self.share),
                            (1.0, self.publish_origins), (15.0, self.report)):
            self.create_timer(period, self.guarded(job))
        self.get_logger().info(f'Fusion des cartes prête : {", ".join(self.drones)}')

    def guarded(self, job):
        """Une erreur dans un traitement est signalée, sans arrêter toute la station."""
        def run():
            try:
                job()
            except Exception as e:      # noqa: BLE001
                self.get_logger().error(f'{job.__name__} : {type(e).__name__} : {e}',
                                        throttle_duration_sec=10.0)
        return run

    # ---------- Où est le repère de chaque drone ? ----------
    def on_odom(self, d, msg):
        p, v = msg.pose.pose.position, msg.twist.twist.linear
        speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
        self.local[d] = (p.x, p.y, speed)
        self.diag[d]['odom'] += 1
        self.diag[d]['vitesse'] = speed

    def on_gps(self, d, msg):
        self.diag[d]['gps'] += 1
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)) or \
                (msg.latitude == 0.0 and msg.longitude == 0.0):
            return
        if msg.status.status < 0:
            self.diag[d]['sans_fix'] += 1      # position quand même utilisable en simulation
        if d not in self.local:
            return
        x, y, speed = self.local[d]
        self.estimators[d].add(msg.latitude, msg.longitude, (x, y), speed)

    def on_antenna(self, msg):
        self.antenna = (msg.latitude, msg.longitude)

    def reference(self):
        return self.estimators[self.drones[0]].origin()

    def offsets(self):
        """Décalage (m) du repère de chaque drone dans le repère monde (jamais None :
        repli sur le départ déclaré tant que le GPS ne donne rien)."""
        return {d: off for d, (off, _) in self.offsets_with_source().items()}

    def offsets_with_source(self):
        ref = self.reference()
        out = {}
        for d in self.drones:
            o = self.estimators[d].origin()
            if ref and o:
                out[d] = (offset_in_world(o, ref), 'gps')
            else:
                out[d] = (self.starts[d], 'depart')
        return out

    def report(self):
        """Explique dans le terminal pourquoi un drone n'a pas de repère GPS."""
        for d in self.drones:
            if self.estimators[d].ready:
                continue
            g = self.diag[d]
            if g['gps'] == 0:
                why = 'aucun message drone/gps reçu par la radio (gps_reader tourne-t-il ?)'
            elif g['odom'] == 0:
                why = 'aucune odométrie reçue'
            elif g['vitesse'] is not None and g['vitesse'] > 0.5:
                why = f'le drone bouge ({g["vitesse"]:.1f} m/s), mesure attendue à l\'arrêt'
            else:
                why = f'{g["gps"]} GPS reçus, {g["sans_fix"]} sans fix'
            self.get_logger().warning(f'{d} : repère GPS pas encore calculé ({why}) ; '
                                   f'position de départ déclarée utilisée {self.starts[d]}')

    def publish_origins(self):
        ref = self.reference()
        ant = gps_to_xy(*self.antenna, *ref) if (ref and self.antenna) else None
        offs = self.offsets_with_source()
        data = {'ref': list(ref) if ref else None,
                'drones': {d: list(o) for d, (o, _) in offs.items()},
                'source': {d: src for d, (_, src) in offs.items()},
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
