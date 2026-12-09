"""Place sur la carte 3D les personnes et objets détectés par YOLO.

Entrées : /drone/detections               (cadres 2D de YOLO, image couleur)
          /drone/depth/points_filtered    (nuage de points, repère camera_link)
          /drone/camera/camera_info       (focale de la caméra couleur)
          TF odom -> camera_link
Sorties : /drone/objects                  (vision_msgs/Detection3DArray : objets confirmés)
          /drone/objects/markers          (visualization_msgs/MarkerArray : pour RViz)

Principe pour chaque cadre :
  1. le cadre définit un "cône" de rayons partant de la caméra ;
  2. on prend les points de profondeur qui tombent dans ce cône ;
  3. on garde le premier plan (l'objet, pas le fond) et on fait la moyenne ;
  4. TF place ce point dans le repère odom ;
  5. la mémoire fusionne les vues d'un même objet et le confirme après plusieurs vues.
"""

from collections import deque

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from drone_basics.processors.object_locator.localization import (
    ObjectMemory, box_to_slopes, estimate_position, intrinsics_from_hfov,
    points_in_box, transform_point)

# Apparence dans RViz : (forme, taille x, y, z, couleur r, g, b)
STYLE = {
    'person': (Marker.CYLINDER, 0.6, 0.6, 1.8, 1.0, 0.2, 0.2),
    'vehicle': (Marker.CUBE,    4.0, 2.0, 1.5, 0.2, 0.5, 1.0),
}
# YOLO hésite souvent entre car / truck / bus pour un même véhicule : on les regroupe
GROUPS = {'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle'}
DEFAULT_STYLE = (Marker.SPHERE, 0.8, 0.8, 0.8, 1.0, 0.8, 0.0)


class ObjectLocator(Node):
    def __init__(self):
        super().__init__('object_locator')
        self.map_frame = self.declare_parameter('map_frame', 'odom').value
        classes = self.declare_parameter('classes', 'person,car,truck').value
        self.min_score = float(self.declare_parameter('min_score', 0.5).value)
        self.max_dt = float(self.declare_parameter('max_time_gap', 0.15).value)
        merge_person = float(self.declare_parameter('merge_distance', 2.0).value)
        merge_vehicle = float(self.declare_parameter('merge_distance_vehicle', 4.0).value)
        sightings = int(self.declare_parameter('min_sightings', 5).value)
        # En rotation rapide, l'image et la profondeur ne correspondent plus : on ignore
        self.max_yaw_rate = float(self.declare_parameter('max_yaw_rate', 0.4).value)
        # Valeurs du modèle Gazebo, utilisées tant que camera_info n'est pas reçu
        self.color_hfov = float(self.declare_parameter('color_hfov', 1.204).value)

        self.classes = {c.strip() for c in classes.split(',') if c.strip()}
        self.memory = ObjectMemory(
            merge_distance={'person': merge_person, 'vehicle': merge_vehicle,
                            'default': merge_person},
            min_sightings=sightings)
        self.intr = None                     # fx, fy, cx, cy de la caméra couleur
        # Les derniers nuages reçus (environ 4 s) : on choisira celui pris
        # au même instant que l'image analysée par YOLO
        self.clouds = deque(maxlen=16)
        self.yaw_rate = 0.0

        # TF : un tampon qui garde l'historique des positions des repères
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(Detection2DArray, '/drone/detections', self.on_detections, 10)
        self.create_subscription(PointCloud2, '/drone/depth/points_filtered', self.on_cloud, 5)
        self.create_subscription(Odometry, '/drone/odom', self.on_odom, 10)
        self.create_subscription(CameraInfo, '/drone/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.pub_objects = self.create_publisher(Detection3DArray, '/drone/objects', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/drone/objects/markers', 10)
        # Toutes les détections localisées de l'image en cours, sans mémoire
        # (pour les missions qui suivent quelqu'un en mouvement)
        self.pub_now = self.create_publisher(Detection3DArray, '/drone/detections_3d', 10)
        self.create_timer(1.0, self.publish_all)

        self.get_logger().info(f'Localisation 3D prête : classes {sorted(self.classes)}, '
                               f'confirmation après {sightings} vues')

    # ---------- Réception des données ----------
    def on_info(self, msg):
        if self.intr is None and msg.k[0] > 0:
            self.intr = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
            self.get_logger().info(f'Caméra couleur : {msg.width}x{msg.height}, '
                                   f'focale {msg.k[0]:.0f} px')

    def on_cloud(self, msg):
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'))
        self.clouds.append((msg.header.stamp, msg.header.frame_id, xyz.reshape(-1, 3)))

    def on_odom(self, msg):
        self.yaw_rate = msg.twist.twist.angular.z

    def closest_cloud(self, stamp):
        """Le nuage dont la date est la plus proche de `stamp`, et l'écart en secondes."""
        t = Time.from_msg(stamp)
        best = min(self.clouds, key=lambda c: abs((t - Time.from_msg(c[0])).nanoseconds))
        gap = abs((t - Time.from_msg(best[0])).nanoseconds) * 1e-9
        return best, gap

    # ---------- Le cœur : détections 2D -> positions 3D ----------
    def on_detections(self, msg):
        if not msg.detections:
            return
        if not self.clouds:
            self.get_logger().warning('Pas encore de nuage de points', throttle_duration_sec=5.0)
            return
        if abs(self.yaw_rate) > self.max_yaw_rate:
            return                           # le drone tourne trop vite : mesure peu fiable
        intr = self.intr or intrinsics_from_hfov(1920, 1080, self.color_hfov)

        # L'image et le nuage doivent dater du même instant : on prend le plus proche
        (cloud_stamp, cloud_frame, xyz), gap = self.closest_cloud(msg.header.stamp)
        if gap > self.max_dt:
            self.get_logger().warning(f'Image et profondeur trop éloignées dans le temps ({gap:.2f} s)',
                                      throttle_duration_sec=5.0)
            return

        # Où était la caméra au moment de la mesure de profondeur ?
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, cloud_frame,
                                                 Time.from_msg(cloud_stamp),
                                                 timeout=Duration(seconds=0.1))
        except TransformException as e:
            self.get_logger().warning(f'TF indisponible : {e}', throttle_duration_sec=5.0)
            return
        t = tf.transform.translation
        r = tf.transform.rotation

        now = Detection3DArray()             # ce qui est vu sur CETTE image
        now.header.frame_id = self.map_frame
        now.header.stamp = msg.header.stamp

        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            if hyp.class_id not in self.classes or hyp.score < self.min_score:
                continue
            cls = GROUPS.get(hyp.class_id, hyp.class_id)
            b = det.bbox
            slopes = box_to_slopes(b.center.position.x, b.center.position.y,
                                   b.size_x, b.size_y, intr)
            p_cam = estimate_position(points_in_box(xyz, slopes))
            if p_cam is None:
                continue                     # trop loin ou caché : pas de profondeur fiable
            p_map = transform_point(p_cam, (t.x, t.y, t.z), (r.x, r.y, r.z, r.w))

            d3 = Detection3D()
            d3.header = now.header
            h3 = ObjectHypothesisWithPose()
            h3.hypothesis.class_id, h3.hypothesis.score = cls, float(hyp.score)
            d3.results.append(h3)
            (d3.bbox.center.position.x, d3.bbox.center.position.y,
             d3.bbox.center.position.z) = (float(v) for v in p_map)
            now.detections.append(d3)

            obj, new = self.memory.update(cls, p_map)
            if new:
                self.get_logger().info(
                    f'>>> Nouveau {obj["cls"]} #{obj["id"]} trouvé en '
                    f'x={obj["pos"][0]:.1f} y={obj["pos"][1]:.1f} m '
                    f'(à {np.linalg.norm(p_cam):.1f} m du drone)')
        self.pub_now.publish(now)
        self.publish_all()

    # ---------- Publication ----------
    def publish_all(self):
        objs = self.memory.confirmed()
        stamp = self.get_clock().now().to_msg()

        arr = Detection3DArray()
        arr.header.frame_id = self.map_frame
        arr.header.stamp = stamp
        markers = MarkerArray()
        for k, o in enumerate(objs):
            x, y, z = (float(v) for v in o['pos'])

            det = Detection3D()
            det.header = arr.header
            det.id = f'{o["cls"]}_{o["id"]}'
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = o['cls']
            hyp.hypothesis.score = float(min(1.0, o['count'] / 10.0))
            hyp.pose.pose.position.x, hyp.pose.pose.position.y, hyp.pose.pose.position.z = x, y, z
            det.results.append(hyp)
            det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.center.position.z = x, y, z
            arr.detections.append(det)

            shape, sx, sy, sz, cr, cg, cb = STYLE.get(o['cls'], DEFAULT_STYLE)
            body = Marker()
            body.header = arr.header
            body.ns, body.id, body.type = 'objets', 2 * k, shape
            body.pose.position.x, body.pose.position.y = x, y
            body.pose.position.z = z
            body.pose.orientation.w = 1.0
            body.scale.x, body.scale.y, body.scale.z = sx, sy, sz
            body.color.r, body.color.g, body.color.b, body.color.a = cr, cg, cb, 0.7

            label = Marker()
            label.header = arr.header
            label.ns, label.id, label.type = 'etiquettes', 2 * k + 1, Marker.TEXT_VIEW_FACING
            label.pose.position.x, label.pose.position.y = x, y
            label.pose.position.z = z + sz / 2 + 0.6
            label.pose.orientation.w = 1.0
            label.scale.z = 0.8
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f'{o["cls"]} #{o["id"]} ({o["count"]} vues)'
            markers.markers += [body, label]

        self.pub_objects.publish(arr)
        self.pub_markers.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectLocator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
