"""Cible désignée au clic dans la vue FPV : suivi visuel de n'importe quel objet + position 3D.

Entrées : /drone/camera/image_raw     images de la caméra couleur
          /drone/camera/camera_info   focale (pour relier pixels et directions)
          /drone/depth/points         nuage de profondeur COMPLET (les petits objets ont
                                      peu de points : on ne prend pas la version allégée)
          /fpv/select                 (sensor_msgs/RegionOfInterest) cadre choisi au clic ;
                                      largeur 0 = annuler la cible
          /fpv/goto_pixel             (geometry_msgs/PointStamped, x = u, y = v) : "va là"
          TF odom -> camera_link
Sorties : /target/detections          (vision_msgs/Detection2DArray) cadre de la cible
          /target/detections_3d       (vision_msgs/Detection3DArray, repère odom, classe 'cible')
                                      -> utilisable par follow_person (voir follow_cible.yaml)
          /target/position            (geometry_msgs/PointStamped, repère odom, durable)
                                      position MÉMORISÉE de la cible (médiane des mesures),
                                      affichée sur la carte ; frame_id vide = pas de cible
          /target/status              (std_msgs/String) 'aucune', 'suivie' ou 'perdue'
          mission/goto                (geometry_msgs/PointStamped) point 3D cliqué (clic droit)

Cible perdue : on ne la cherche plus dans toute l'image, mais seulement autour de l'endroit
où sa position mémorisée se projette dans l'image (et pas du tout si elle est hors champ).
"""

import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, RegionOfInterest
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import (Detection2D, Detection2DArray, Detection3D, Detection3DArray,
                             ObjectHypothesisWithPose)

from drone_basics.common.image_utils import image_to_bgr
from drone_basics.processors.object_locator.localization import (
    box_to_slopes, estimate_position, intrinsics_from_hfov, points_in_box, transform_point)
from drone_basics.processors.target.target_memory import TargetMemory, project, search_window
from drone_basics.processors.target.visual_tracker import LOST, SKIP, TRACKING, ClickTracker

CLASS = 'cible'


class TargetTracker(Node):
    def __init__(self):
        super().__init__('target_tracker')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.tracker = ClickTracker(scale=float(P('scale', 0.5)),
                                    redetect_threshold=float(P('redetect_threshold', 0.65)),
                                    redetect_every=int(P('redetect_every', 3)))
        self.max_range = float(P('max_range', 18.0))       # m : au-delà, profondeur peu fiable
        self.memory = TargetMemory(window=int(P('memory_window', 10)),
                                   outlier=float(P('memory_outlier', 3.0)))
        self.image = None
        self.intr = None
        self.clouds = deque(maxlen=8)
        self.last_status = None
        self.goto_pending, self.goto_timer = False, None
        self.box_size = None                 # taille (px) du dernier cadre suivi
        self.lost_since = None
        self.last_search = 'init'
        self.pos_pub_time = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        one = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Image, '/drone/camera/image_raw', self.on_image, one)
        self.create_subscription(CameraInfo, '/drone/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/drone/depth/points', self.on_cloud,
                                 qos_profile_sensor_data)
        self.create_subscription(RegionOfInterest, '/fpv/select', self.on_select, 10)
        self.create_subscription(PointStamped, '/fpv/goto_pixel', self.on_goto_pixel, 10)
        self.pub_2d = self.create_publisher(Detection2DArray, '/target/detections', 10)
        self.pub_3d = self.create_publisher(Detection3DArray, '/target/detections_3d', 10)
        self.pub_pos = self.create_publisher(PointStamped, '/target/position', latched)
        self.pub_status = self.create_publisher(String, '/target/status', 10)
        self.pub_goto = self.create_publisher(PointStamped, 'mission/goto', 10)
        self.create_timer(1.0, self.publish_status)
        self.get_logger().info('Cible au clic prête : clic gauche dans la vue FPV pour désigner')

    # ---------- Réception ----------
    def on_info(self, msg):
        if msg.k[0] > 0:
            self.intr = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_cloud(self, msg):
        if self.tracker.state == 'aucune' and not self.goto_pending:
            return                                   # rien à localiser : on économise
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z')).reshape(-1, 3)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        self.clouds.append((msg.header.stamp, msg.header.frame_id, xyz))

    def on_select(self, msg):
        if msg.width == 0 or msg.height == 0:
            self.tracker.reset()
            self.memory.reset()
            self.publish_position(force=True)
            self.get_logger().info('Cible annulée')
            self.publish_status()
            return
        if self.image is None:
            self.get_logger().warning('Pas encore d\'image de la caméra')
            return
        bgr = image_to_bgr(self.image)
        self.tracker.select(bgr, (msg.x_offset, msg.y_offset, msg.width, msg.height))
        self.memory.reset()
        self.box_size = max(msg.width, msg.height)
        self.lost_since, self.last_search = None, 'init'
        self.get_logger().info(f'>>> Nouvelle cible : cadre de {msg.width} x {msg.height} px')
        self.publish_status()

    # ---------- À chaque image : suivi visuel + position 3D ----------
    def on_image(self, msg):
        self.image = msg
        if self.tracker.state == 'aucune':
            return
        try:
            bgr = image_to_bgr(msg)
        except ValueError:
            return
        search = None
        if self.tracker.state == LOST:
            search = self.search_region(msg, bgr.shape[1], bgr.shape[0])
            self.log_search(search)
        state, box = self.tracker.update(bgr, search)
        if state == LOST and self.lost_since is None:
            self.lost_since = time.time()
        elif state == TRACKING:
            if self.lost_since is not None:
                self.get_logger().info('Cible retrouvée')
            self.lost_since, self.last_search = None, 'init'
        if state != self.last_status:
            self.publish_status()
        arr2 = Detection2DArray()
        arr2.header = msg.header
        arr3 = Detection3DArray()
        arr3.header.frame_id = 'odom'
        arr3.header.stamp = msg.header.stamp
        if box is not None:
            x, y, w, h = box
            self.box_size = max(w, h)
            d2 = Detection2D()
            d2.header = msg.header
            d2.bbox.center.position.x, d2.bbox.center.position.y = x + w / 2, y + h / 2
            d2.bbox.size_x, d2.bbox.size_y = float(w), float(h)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = CLASS, 1.0
            d2.results.append(hyp)
            arr2.detections.append(d2)
            p = self.localize(msg.header.stamp, x + w / 2, y + h / 2, w, h, shrink=0.6)
            if p is not None and self.memory.add(p, time.time()):
                d3 = Detection3D()
                d3.header = arr3.header
                d3.id = CLASS
                h3 = ObjectHypothesisWithPose()
                h3.hypothesis.class_id, h3.hypothesis.score = CLASS, 1.0
                d3.results.append(h3)
                (d3.bbox.center.position.x, d3.bbox.center.position.y,
                 d3.bbox.center.position.z) = (float(v) for v in p)
                arr3.detections.append(d3)
                if self.tracker.template_depth is None:     # distance au moment du clic
                    pc = self.memory_in_camera(msg.header.frame_id or 'camera_link')
                    if pc is not None and pc[0] > 0.3:
                        self.tracker.template_depth = float(pc[0])
                self.publish_position()
        self.pub_2d.publish(arr2)
        self.pub_3d.publish(arr3)

    # ---------- Où chercher la cible perdue ----------
    def memory_in_camera(self, frame):
        """Position mémorisée (odom) -> repère de la caméra, ou None."""
        p = self.memory.position()
        if p is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(frame, 'odom', Time())
        except TransformException:
            return None
        t, r = tf.transform.translation, tf.transform.rotation
        return transform_point(p, (t.x, t.y, t.z), (r.x, r.y, r.z, r.w))

    def search_region(self, msg, img_w, img_h):
        pc = self.memory_in_camera(msg.header.frame_id or 'camera_link')
        if pc is None:
            return None                       # position inconnue : toute l'image
        intr = self.intr or intrinsics_from_hfov(1280, 720, 1.204)
        lost_s = time.time() - self.lost_since if self.lost_since else 0.0
        return search_window(pc, intr, img_w, img_h, self.box_size,
                             self.tracker.template_depth, lost_s)

    def log_search(self, search):
        kind = 'image' if search is None else ('hors' if search == SKIP else 'zone')
        if kind == self.last_search:
            return
        self.last_search = kind
        if kind == 'hors':
            self.get_logger().info('Cible perdue, hors champ : en attente qu\'elle revienne')
        elif kind == 'zone':
            self.get_logger().info(f'Cible perdue : recherche autour de sa position '
                                   f'(rayon {search[2]:.0f} px)')
        else:
            self.get_logger().info('Cible perdue, position 3D inconnue : recherche dans '
                                   'toute l\'image')

    def publish_position(self, force=False):
        now = time.time()
        if not force and now - self.pos_pub_time < 0.5:
            return
        self.pos_pub_time = now
        out = PointStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        p = self.memory.position()
        if p is not None:
            out.header.frame_id = 'odom'
            out.point.x, out.point.y, out.point.z = p
        self.pub_pos.publish(out)

    def localize(self, stamp, u, v, w, h, shrink=0.6):
        """Cadre de l'image (centre u, v, taille w, h) -> point 3D dans le repère odom."""
        if not self.clouds:
            return None
        t = Time.from_msg(stamp)
        cs, frame, xyz = min(self.clouds,
                             key=lambda c: abs((t - Time.from_msg(c[0])).nanoseconds))
        if abs((t - Time.from_msg(cs)).nanoseconds) * 1e-9 > 0.3:
            return None
        intr = self.intr or intrinsics_from_hfov(1280, 720, 1.204)
        near = xyz[np.linalg.norm(xyz, axis=1) <= self.max_range]
        p_cam = estimate_position(points_in_box(near, box_to_slopes(u, v, w, h, intr, shrink)),
                                  min_points=3, depth_band=0.5)
        if p_cam is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform('odom', frame, Time.from_msg(cs),
                                                 timeout=Duration(seconds=0.05))
        except TransformException:
            return None
        tr, r = tf.transform.translation, tf.transform.rotation
        return transform_point(p_cam, (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))

    # ---------- Clic droit : "va là" ----------
    def on_goto_pixel(self, msg):
        if self.image is None:
            return
        self.goto_pending = True                 # le nuage complet est nécessaire
        self.pending_goto = (msg.point.x, msg.point.y, self.image.header.stamp)
        if self.goto_timer is not None:
            self.goto_timer.cancel()
        self.goto_timer = self.create_timer(0.4, self.finish_goto)   # un nuage récent arrive

    def finish_goto(self):
        self.goto_timer.cancel()                  # minuterie à usage unique
        if not self.goto_pending:
            return
        self.goto_pending = False
        u, v, stamp = self.pending_goto
        stamp = self.clouds[-1][0] if self.clouds else stamp
        p = self.localize(stamp, u, v, 24, 24, shrink=1.0)
        if p is None:
            self.get_logger().warning('Clic droit : pas de profondeur à cet endroit '
                                      '(ciel, ou trop loin)')
            return
        out = PointStamped()
        out.header.frame_id = 'odom'
        out.header.stamp = self.get_clock().now().to_msg()
        out.point.x, out.point.y, out.point.z = (float(c) for c in p)
        self.pub_goto.publish(out)
        self.get_logger().info(f'>>> Va là : x={p[0]:.1f} y={p[1]:.1f} (sol à z={p[2]:.1f})')

    def publish_status(self):
        self.last_status = self.tracker.state
        self.pub_status.publish(String(data=self.tracker.state))


def main(args=None):
    rclpy.init(args=args)
    node = TargetTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
