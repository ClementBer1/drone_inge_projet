"""Identification des personnes : silhouettes + visages, reliés dans une bibliothèque.

Entrées : /drone/camera/image_raw        images (gardées quelques instants)
          /drone/detections              personnes détectées par YOLO (cadres 2D)
          /faces/detections              visages (face_detector lancé sur la caméra du drone),
                                         avec le NOM reconnu ou 'inconnu'
          /drone/depth/points_filtered   profondeur, pour la position 3D
          /drone/camera/camera_info, TF odom -> camera_link
Sorties : /people/identities             (Detection2DArray) cadre + étiquette « P003 Clément »
          /people/identities_3d          (Detection3DArray, repère odom) id = P003,
                                         class_id = nom ou 'inconnu', score = 1 si visage déjà vu
Bibliothèque : ~/drone_inge_projet/identites/ (enregistrée toutes les 30 s et à l'arrêt)
"""

from collections import deque

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import (Detection2D, Detection2DArray, Detection3D, Detection3DArray,
                             ObjectHypothesisWithPose)

from drone_basics.common.image_utils import image_to_bgr
from drone_basics.processors.identity.library import UNKNOWN, IdentityLibrary
from drone_basics.processors.identity.silhouette import signature
from drone_basics.processors.object_locator.localization import (
    box_to_slopes, estimate_position, intrinsics_from_hfov, points_in_box, transform_point)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class PersonIdentifier(Node):
    def __init__(self):
        super().__init__('person_identifier')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.min_height = int(P('min_box_height', 70))     # px : silhouette trop petite sinon
        self.min_score = float(P('min_score', 0.5))
        self.lib = IdentityLibrary(match_threshold=float(P('match_threshold', 0.70)),
                                   new_threshold=float(P('new_threshold', 0.60)))
        self.images = deque(maxlen=20)       # (date, message) : retrouver l'image d'une détection
        self.faces = deque(maxlen=20)        # (date, [(nom, x, y, w, h)])
        self.clouds = deque(maxlen=12)
        self.intr = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        one = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=2)
        self.create_subscription(Image, '/drone/camera/image_raw', self.on_image, one)
        self.create_subscription(Detection2DArray, '/drone/detections', self.on_detections, 10)
        self.create_subscription(Detection2DArray, '/faces/detections', self.on_faces, 10)
        self.create_subscription(PointCloud2, '/drone/depth/points_filtered', self.on_cloud, 5)
        self.create_subscription(CameraInfo, '/drone/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.pub_2d = self.create_publisher(Detection2DArray, '/people/identities', 10)
        self.pub_3d = self.create_publisher(Detection3DArray, '/people/identities_3d', 10)
        self.create_timer(30.0, self.lib.save)
        self.create_timer(1.0, self.publish_known)
        known = ', '.join(self.lib.label(p) for p in self.lib.people) or 'aucune'
        self.get_logger().info(f'Bibliothèque chargée : {known}')

    # ---------- Réception ----------
    def on_image(self, msg):
        self.images.append((stamp_s(msg.header.stamp), msg))

    def on_info(self, msg):
        if msg.k[0] > 0:
            self.intr = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_cloud(self, msg):
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z')).reshape(-1, 3)
        self.clouds.append((msg.header.stamp, msg.header.frame_id, xyz))

    def on_faces(self, msg):
        faces = [(d.results[0].hypothesis.class_id,
                  d.bbox.center.position.x - d.bbox.size_x / 2,
                  d.bbox.center.position.y - d.bbox.size_y / 2, d.bbox.size_x, d.bbox.size_y)
                 for d in msg.detections if d.results]
        self.faces.append((stamp_s(msg.header.stamp), faces))

    # ---------- Le cœur : chaque personne détectée -> identité ----------
    def on_detections(self, msg):
        t = stamp_s(msg.header.stamp)
        img_msg = next((m for ts, m in self.images if abs(ts - t) < 1e-3), None)
        if img_msg is None:
            return                                   # image trop ancienne, déjà oubliée
        try:
            bgr = image_to_bgr(img_msg)
        except ValueError:
            return
        faces = min(self.faces, key=lambda f: abs(f[0] - t), default=(None, []))
        faces = faces[1] if faces[0] is not None and abs(faces[0] - t) < 0.15 else []

        out2 = Detection2DArray()
        out2.header = msg.header
        for d in msg.detections:
            if not d.results or d.results[0].hypothesis.class_id != 'person' \
                    or d.results[0].hypothesis.score < self.min_score:
                continue
            b = d.bbox
            box = (b.center.position.x - b.size_x / 2, b.center.position.y - b.size_y / 2,
                   b.size_x, b.size_y)
            if box[3] < self.min_height:
                continue
            sig = signature(bgr, box)
            if sig is None:
                continue
            pos = self.localize(msg.header.stamp, b.center.position.x, b.center.position.y,
                                b.size_x, b.size_y)
            x, y, w, h = (int(v) for v in box)
            crop = bgr[max(0, y):y + h, max(0, x):x + w]
            pid = self.lib.observe(sig, pos, crop, now=t)
            if pid is None:
                continue
            # Un visage dans le haut de la silhouette lui appartient
            for name, fx, fy, fw, fh in faces:
                cx, cy = fx + fw / 2, fy + fh / 2
                if box[0] <= cx <= box[0] + box[2] and box[1] <= cy <= box[1] + 0.35 * box[3]:
                    fcrop = bgr[max(0, int(fy)):int(fy + fh), max(0, int(fx)):int(fx + fw)]
                    pid = self.lib.link_face(pid, name, fcrop)
            det = Detection2D()
            det.header, det.bbox, det.id = msg.header, d.bbox, pid
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.lib.label(pid)
            hyp.hypothesis.score = 1.0 if self.lib.has_face(pid) else 0.0
            det.results.append(hyp)
            out2.detections.append(det)
        self.pub_2d.publish(out2)
        for e in self.lib.pop_events():
            self.get_logger().info(f'>>> {e}')

    def localize(self, stamp, u, v, w, h):
        if not self.clouds:
            return None
        t = Time.from_msg(stamp)
        cs, frame, xyz = min(self.clouds, key=lambda c: abs((t - Time.from_msg(c[0])).nanoseconds))
        if abs((t - Time.from_msg(cs)).nanoseconds) * 1e-9 > 0.3:
            return None
        intr = self.intr or intrinsics_from_hfov(1280, 720, 1.204)
        p_cam = estimate_position(points_in_box(xyz, box_to_slopes(u, v, w, h, intr)))
        if p_cam is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform('odom', frame, Time.from_msg(cs),
                                                 timeout=Duration(seconds=0.05))
        except TransformException:
            return None
        tr, r = tf.transform.translation, tf.transform.rotation
        return transform_point(p_cam, (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))

    def publish_known(self):
        """Toutes les identités connues, avec leur dernière position (pour les missions)."""
        out = Detection3DArray()
        out.header.frame_id = 'odom'
        out.header.stamp = self.get_clock().now().to_msg()
        for pid, p in self.lib.people.items():
            if p['position'] is None:
                continue
            d = Detection3D()
            d.header, d.id = out.header, pid
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = p['name']
            hyp.hypothesis.score = 1.0 if p['faces'] > 0 else 0.0
            d.results.append(hyp)
            d.bbox.center.position.x, d.bbox.center.position.y = p['position']
            out.detections.append(d)
        self.pub_3d.publish(out)

    def destroy_node(self):
        self.lib.save()
        self.get_logger().info('Bibliothèque enregistrée :')
        for line in self.lib.summary():
            self.get_logger().info('   ' + line)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PersonIdentifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
