"""Vue FPV : ce que voit le drone, avec les détections et la cible suivie.

Entrées : /drone/camera/image_raw      (image de la caméra, 15 images/s)
          /drone/detections            (cadres YOLO, 2D)
          /drone/camera/camera_info    (focale, pour projeter la cible)
          mission/target               (position 3D de la cible suivie, si une mission en a une)
          mission/status               (état de la mission)
          TF odom -> camera_link       (pour savoir où la cible apparaît dans l'image)

Affiche une fenêtre OpenCV :
  - cadres verts : personnes détectées par YOLO ; cadres bleus : véhicules ;
  - viseur rouge : là où la mission pense que la cible se trouve (projection 3D -> image).
    Si le viseur n'est pas sur la personne, c'est que l'estimation de sa position dérive ;
  - cadre magenta : l'objet désigné au clic (suivi par target_tracker) ;
  - étiquette jaune : l'identité de chaque personne (« P003 Clement », person_identifier),
    avec ✓ si son visage a déjà été relié à sa silhouette.

SOURIS ET CLAVIER :
  clic gauche              : désigner l'objet sous la souris comme cible (cadre de 80 px)
  clic gauche + glisser    : encadrer précisément l'objet à suivre
  clic droit               : "va là" (point 3D sous la souris, pour goto_mission)
  c : annuler la cible     s : capture d'écran (~/drone_inge_projet/maps)
"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')     # fenêtre fiable sous Ubuntu (Wayland)

import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, RegionOfInterest
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from drone_basics.common.image_utils import image_to_bgr
from drone_basics.processors.object_locator.localization import transform_point

COLORS = {'person': (0, 220, 0), 'car': (255, 160, 0), 'truck': (255, 160, 0)}   # BGR
SAVE_DIR = os.path.expanduser('~/drone_inge_projet/maps')


class FpvView(Node):
    def __init__(self, node_name='fpv_view', window=True):
        super().__init__(node_name)
        self.width = int(self.declare_parameter('window_width', 960).value)
        self.image = None
        self.dets, self.dets_time = [], 0.0
        self.target, self.target_time = None, 0.0
        self.status = ''
        self.intr = None
        self.frames, self.t0, self.fps = 0, time.time(), 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        one = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, '/drone/camera/image_raw', self.on_image, one)
        self.create_subscription(Detection2DArray, '/drone/detections', self.on_dets, 10)
        self.create_subscription(CameraInfo, '/drone/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(PointStamped, 'mission/target', self.on_target, 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'mission/status', self.on_status, latched)
        # Cible désignée au clic (target_tracker)
        self.create_subscription(Detection2DArray, '/target/detections', self.on_target_box, 10)
        self.create_subscription(String, '/target/status', self.on_target_status, 10)
        self.pub_select = self.create_publisher(RegionOfInterest, '/fpv/select', 10)
        self.pub_goto_px = self.create_publisher(PointStamped, '/fpv/goto_pixel', 10)
        self.target_box, self.target_box_time, self.target_status = None, 0.0, 'aucune'
        self.idents, self.idents_time = [], 0.0
        self.create_subscription(Detection2DArray, '/people/identities', self.on_idents, 10)
        self.drag_start, self.drag_now = None, None
        self.disp_scale = 1.0
        self.window_ready = False
        if window:                                             # sinon : le tableau de bord dessine
            self.create_timer(1.0 / 15.0, self.show)           # affichage à 15 images/s
            self.get_logger().info('Vue FPV : fenêtre « Vue du drone » (touche s = capture)')

    # ---------- Réception ----------
    def on_image(self, msg):
        self.image = msg

    def on_dets(self, msg):
        self.dets = [(d.results[0].hypothesis.class_id, d.results[0].hypothesis.score,
                      d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x,
                      d.bbox.size_y) for d in msg.detections if d.results]
        self.dets_time = time.time()

    def on_info(self, msg):
        if msg.k[0] > 0:
            self.intr = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_target(self, msg):
        self.target = (msg.point.x, msg.point.y, msg.point.z)
        self.target_time = time.time()

    def on_status(self, msg):
        self.status = msg.data

    def on_target_box(self, msg):
        if msg.detections:
            b = msg.detections[0].bbox
            self.target_box = (b.center.position.x - b.size_x / 2, b.center.position.y - b.size_y / 2,
                               b.size_x, b.size_y)
            self.target_box_time = time.time()

    def on_idents(self, msg):
        self.idents = [(d.results[0].hypothesis.class_id, d.results[0].hypothesis.score > 0.5,
                        d.bbox.center.position.x - d.bbox.size_x / 2,
                        d.bbox.center.position.y - d.bbox.size_y / 2)
                       for d in msg.detections if d.results]
        self.idents_time = time.time()

    def on_target_status(self, msg):
        self.target_status = msg.data

    # ---------- Souris : désigner une cible, ou "va là" ----------
    def on_mouse(self, event, x, y, flags, param):
        u, v = x / self.disp_scale, y / self.disp_scale        # fenêtre -> image complète
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start, self.drag_now = (u, v), (u, v)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_now = (u, v)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.end_drag(u, v)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.goto_pixel(u, v)

    def end_drag(self, u, v):
        """Fin du clic gauche (en pixels de l'image complète) : désigne la cible."""
        (u0, v0), (u1, v1) = self.drag_start, (u, v)
        self.drag_start = self.drag_now = None
        if abs(u1 - u0) < 10 and abs(v1 - v0) < 10:            # simple clic : cadre de 80 px
            box = (u1 - 40, v1 - 40, 80, 80)
        else:                                                  # cadre tracé à la souris
            box = (min(u0, u1), min(v0, v1), abs(u1 - u0), abs(v1 - v0))
        roi = RegionOfInterest()
        roi.x_offset, roi.y_offset = int(max(0, box[0])), int(max(0, box[1]))
        roi.width, roi.height = int(box[2]), int(box[3])
        self.pub_select.publish(roi)
        self.get_logger().info(f'Cible désignée : cadre {roi.width} x {roi.height} px')

    def goto_pixel(self, u, v):
        p = PointStamped()
        p.point.x, p.point.y = float(u), float(v)
        self.pub_goto_px.publish(p)
        self.get_logger().info('Clic droit : "va là" envoyé')

    def cancel_target(self):
        self.pub_select.publish(RegionOfInterest())             # largeur 0 = annuler

    # ---------- Projection de la cible dans l'image ----------
    def project_target(self, frame_id):
        """Position de la cible (repère odom) -> pixel (u, v) dans l'image, ou None."""
        if self.target is None or self.intr is None or time.time() - self.target_time > 2.0:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(frame_id, 'odom', Time())
        except TransformException:
            return None
        t, r = tf.transform.translation, tf.transform.rotation
        # La cible est au sol (z du point de départ) : on vise le milieu du corps, ~0,9 m
        p = transform_point((self.target[0], self.target[1], self.target[2] + 0.9),
                            (t.x, t.y, t.z), (r.x, r.y, r.z, r.w))
        if p[0] <= 0.3:                                     # derrière la caméra
            return None
        fx, fy, cx, cy = self.intr
        return int(cx + fx * (-p[1] / p[0])), int(cy + fy * (-p[2] / p[0])), float(p[0])

    # ---------- Affichage ----------
    def render(self):
        """Image de la caméra avec tous les dessins (BGR, pleine taille), ou None."""
        if self.image is None:
            return None
        try:
            img = image_to_bgr(self.image)
        except ValueError:
            return None
        h, w = img.shape[:2]
        fresh = time.time() - self.dets_time < 1.0          # détections de moins d'une seconde
        for cls, score, cx, cy, bw, bh in (self.dets if fresh else []):
            color = COLORS.get(cls, (200, 200, 200))
            x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
            cv2.rectangle(img, (x0, y0), (int(cx + bw / 2), int(cy + bh / 2)), color, 3)
            cv2.putText(img, f'{cls} {score:.2f}', (x0, max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Identités des personnes (jaune), au-dessus de leur cadre
        if time.time() - self.idents_time < 1.0:
            for label, face, x, y in self.idents:
                text = label + ('  [visage]' if face else '')
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                yy = max(th + 40, int(y) - 40)
                cv2.rectangle(img, (int(x), yy - th - 8), (int(x) + tw + 8, yy + 6), (0, 0, 0), -1)
                cv2.putText(img, text, (int(x) + 4, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 255), 2)

        # Cible désignée au clic (magenta)
        if self.target_box is not None and time.time() - self.target_box_time < 1.0:
            x, y, bw, bh = (int(v) for v in self.target_box)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 0, 255), 4)
            cv2.putText(img, 'CIBLE CLIQUEE', (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 0, 255), 2)
        elif self.target_status == 'perdue':
            cv2.putText(img, 'CIBLE CLIQUEE PERDUE : recherche...', (15, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
        if self.drag_start is not None:                        # cadre en cours de tracé
            (u0, v0), (u1, v1) = self.drag_start, self.drag_now
            cv2.rectangle(img, (int(u0), int(v0)), (int(u1), int(v1)), (255, 0, 255), 2)

        proj = self.project_target(self.image.header.frame_id or 'camera_link')
        if proj is not None:
            u, v, dist = proj
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(img, (u, v), 35, (0, 0, 255), 3)
                cv2.line(img, (u - 55, v), (u - 20, v), (0, 0, 255), 3)
                cv2.line(img, (u + 20, v), (u + 55, v), (0, 0, 255), 3)
                cv2.line(img, (u, v - 55), (u, v - 20), (0, 0, 255), 3)
                cv2.line(img, (u, v + 20), (u, v + 55), (0, 0, 255), 3)
                cv2.putText(img, f'CIBLE {dist:.1f} m', (u + 40, v - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:                                           # hors champ : flèche sur le bord
                ex = int(np.clip(u, 30, w - 30))
                ey = int(np.clip(v, 30, h - 30))
                cv2.arrowedLine(img, (w // 2, h // 2), (ex, ey), (0, 0, 255), 4, tipLength=0.05)
                cv2.putText(img, 'CIBLE HORS CHAMP', (w // 2 - 160, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        self.frames += 1
        if time.time() - self.t0 > 2.0:
            self.fps = self.frames / (time.time() - self.t0)
            self.frames, self.t0 = 0, time.time()
        cv2.putText(img, f'{self.status}   {self.fps:.0f} img/s', (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        return img

    def show(self):
        img = self.render()
        if img is None:
            return
        h, w = img.shape[:2]
        self.disp_scale = self.width / w
        cv2.imshow('Vue du drone', cv2.resize(img, (self.width, int(h * self.disp_scale))))
        if not self.window_ready:                               # la fenêtre existe maintenant
            cv2.setMouseCallback('Vue du drone', self.on_mouse)
            self.window_ready = True
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            self.cancel_target()
        if key == ord('s'):
            os.makedirs(SAVE_DIR, exist_ok=True)
            name = os.path.join(SAVE_DIR, f'fpv_{datetime.now():%Y%m%d_%H%M%S}.png')
            cv2.imwrite(name, img)
            self.get_logger().info(f'Capture : {name}')


def main(args=None):
    rclpy.init(args=args)
    node = FpvView()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
