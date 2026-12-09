"""Détection de personnes et d'objets sur l'image de la caméra, avec YOLO.

Entrée  : /drone/camera/image_raw     (sensor_msgs/Image)
Sorties : /drone/detections           (vision_msgs/Detection2DArray : cadres, classes, scores)
          /drone/detections/image     (image annotée avec les cadres, pour RViz)

Paramètres :
    model          : chemin du modèle YOLO (.pt)
    confidence     : score minimum pour garder une détection (0 à 1)
    image_size     : taille à laquelle YOLO redimensionne l'image (640 = standard)
    classes        : classes à garder, séparées par des virgules ('person,car'), '' = toutes
    publish_image  : publier l'image annotée (désactiver pour économiser du calcul)
"""

import os
import time
from collections import Counter

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
import torch
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

DEFAULT_MODEL = os.path.expanduser('~/drone_inge_projet/models/yolo11n.pt')


# ---------- Conversions image ROS <-> tableau numpy (sans cv_bridge) ----------
def image_to_bgr(msg):
    """sensor_msgs/Image (rgb8 ou bgr8) -> tableau numpy (H, W, 3) en BGR, l'ordre d'OpenCV."""
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'encodage non géré : {msg.encoding}')
    # Une ligne de l'image occupe msg.step octets (parfois un peu plus que width * 3)
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == 'rgb8':
        img = img[:, :, ::-1]                        # RGB -> BGR
    return np.ascontiguousarray(img)


def bgr_to_image(bgr, header):
    """Tableau numpy BGR -> sensor_msgs/Image en rgb8."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = bgr.shape[:2]
    msg.encoding = 'rgb8'
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(bgr[:, :, ::-1]).tobytes()
    return msg


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        model_path = self.declare_parameter('model', DEFAULT_MODEL).value
        self.conf = float(self.declare_parameter('confidence', 0.4).value)
        self.imgsz = int(self.declare_parameter('image_size', 640).value)
        classes = self.declare_parameter('classes', '').value
        self.publish_image = bool(self.declare_parameter('publish_image', True).value)

        # Chargement du réseau de neurones (quelques secondes)
        # Sur processeur, PyTorch prend par défaut TOUS les cœurs, et Gazebo ralentit.
        # On limite le nombre de cœurs et le nombre d'images analysées par seconde.
        torch.set_num_threads(int(self.declare_parameter('threads', 2).value))
        self.min_period = 1.0 / float(self.declare_parameter('max_rate', 5.0).value)
        self.last_run = 0.0
        self.model = YOLO(model_path)
        names = self.model.names                     # {0: 'person', 1: 'bicycle', ...}

        # Classes demandées -> numéros de classes pour YOLO (None = toutes)
        wanted = [c.strip() for c in classes.split(',') if c.strip()]
        unknown = [c for c in wanted if c not in names.values()]
        if unknown:
            self.get_logger().warning(f'Classes inconnues ignorées : {unknown}')
        self.class_ids = [i for i, n in names.items() if n in wanted] or None

        # File d'attente de 1 image : si YOLO est lent, on traite toujours la plus récente
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(Image, '/drone/camera/image_raw', self.on_image, qos)
        self.pub = self.create_publisher(Detection2DArray, '/drone/detections', 10)
        self.pub_image = self.create_publisher(Image, '/drone/detections/image', 10)

        self.frames = 0
        self.seen = Counter()
        self.t0 = time.time()
        self.get_logger().info(
            f'YOLO prêt : {os.path.basename(model_path)}, confiance min {self.conf}, '
            f'classes : {wanted if wanted else "toutes"}')

    def on_image(self, msg):
        now = time.time()
        if now - self.last_run < self.min_period:
            return                           # image ignorée : on respecte max_rate
        self.last_run = now
        try:
            bgr = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warning(str(e), throttle_duration_sec=5.0)
            return

        # ----- Le réseau de neurones -----
        result = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf,
                                    classes=self.class_ids, verbose=False)[0]

        # ----- Conversion des résultats en message ROS standard -----
        out = Detection2DArray()
        out.header = msg.header                      # même date et même repère que l'image
        boxes = result.boxes
        xywh = boxes.xywh.cpu().numpy()              # centre x, centre y, largeur, hauteur (pixels)
        scores = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        for (cx, cy, w, h), score, c in zip(xywh, scores, class_ids):
            det = Detection2D()
            det.header = msg.header
            det.bbox.center.position.x = float(cx)
            det.bbox.center.position.y = float(cy)
            det.bbox.size_x = float(w)
            det.bbox.size_y = float(h)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = result.names[int(c)]
            hyp.hypothesis.score = float(score)
            det.results.append(hyp)
            out.detections.append(det)
            self.seen[result.names[int(c)]] += 1

        self.pub.publish(out)
        if self.publish_image:
            self.pub_image.publish(bgr_to_image(result.plot(), msg.header))

        # ----- Bilan toutes les 5 secondes -----
        self.frames += 1
        elapsed = time.time() - self.t0
        if elapsed >= 5.0:
            vu = ', '.join(f'{n} x{k}' for n, k in self.seen.most_common()) or 'rien'
            self.get_logger().info(f'{self.frames / elapsed:.1f} images/s | détecté : {vu}')
            self.frames, self.seen, self.t0 = 0, Counter(), time.time()


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
