"""Détection ET reconnaissance de visages sur un flux d'images ROS.

Entrée  : image_topic (par défaut /webcam/image_raw ; sur le drone /drone/camera/image_raw)
Sorties : /faces/detections  (vision_msgs/Detection2DArray)
                             class_id = nom de la personne, 'inconnu', ou 'face'
                             si la reconnaissance est désactivée
          /faces/image       (image annotée : cadres, 5 points, noms)

Paramètres :
    image_topic      : images à analyser
    recognize        : true = reconnaître les personnes enregistrées (si le modèle SFace existe)
    score_threshold  : score minimum de détection (0 à 1)
    match_threshold  : similarité minimum pour reconnaître quelqu'un (0.363 conseillé)
    max_width        : largeur de travail (l'image est réduite avant détection)

Les personnes connues sont lues dans ~/drone_inge_projet/visages/ et rechargées
automatiquement quand on en ajoute une (enregistrer_visage.py), sans relancer le nœud.
"""

import os
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from drone_basics.common.image_utils import bgr_to_image, image_to_bgr
from drone_basics.processors.face.faces import (COSINE_THRESHOLD, DEFAULT_MODEL, SFACE_MODEL,
                                                UNKNOWN, FaceDatabase, FaceDetector,
                                                FaceRecognizer)


class FaceDetectorNode(Node):
    def __init__(self):
        super().__init__('face_detector')
        P = lambda name, default: self.declare_parameter(name, default).value
        topic = P('image_topic', '/webcam/image_raw')
        self.publish_image = bool(P('publish_image', True))   # false : économise du calcul
        self.detector = FaceDetector(P('model', DEFAULT_MODEL),
                                     float(P('score_threshold', 0.8)),
                                     int(P('max_width', 640)))

        # Reconnaissance : seulement si demandée et si le modèle SFace est présent
        self.recognizer, self.base = None, None
        if P('recognize', True):
            if os.path.exists(SFACE_MODEL):
                self.recognizer = FaceRecognizer()
                self.base = FaceDatabase(threshold=float(P('match_threshold', COSINE_THRESHOLD)))
                known = ', '.join(self.base.people) or 'personne pour l\'instant'
                self.get_logger().info(f'Reconnaissance active. Personnes connues : {known}')
            else:
                self.get_logger().warning(f'Modèle SFace absent ({SFACE_MODEL}) : '
                                          f'détection seule, sans reconnaissance')
        self.create_timer(5.0, self.check_database)

        # File d'attente d'une image : on traite toujours la plus récente
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, topic, self.on_image, qos)
        self.pub = self.create_publisher(Detection2DArray, '/faces/detections', 10)
        self.pub_image = self.create_publisher(Image, '/faces/image', 10)
        self.frames, self.t0, self.fps = 0, time.time(), 0.0
        self.seen = set()
        self.get_logger().info(f'Visages : écoute de {topic}')

    def check_database(self):
        if self.base is not None and self.base.reload_if_changed():
            self.get_logger().info(f'Personnes connues mises à jour : '
                                   f'{", ".join(self.base.people) or "aucune"}')

    def on_image(self, msg):
        try:
            bgr = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warning(str(e), throttle_duration_sec=5.0)
            return
        faces = self.detector.detect(bgr)

        # Qui est-ce ?
        names, labels = [], []
        for f in faces:
            if self.recognizer is not None and self.base.people:
                name, sim = self.base.identify(self.recognizer.embedding(bgr, f)[0])
                labels.append(f'{name} {sim:.2f}')
            elif self.recognizer is not None:
                name = UNKNOWN
                labels.append(UNKNOWN)
            else:
                name = 'face'
                labels.append(f'visage {f["score"]:.2f}')
            names.append(name)

        out = Detection2DArray()
        out.header = msg.header
        for i, (f, name) in enumerate(zip(faces, names)):
            x, y, w, h = f['box']
            det = Detection2D()
            det.header = msg.header
            det.id = str(i)
            det.bbox.center.position.x, det.bbox.center.position.y = x + w / 2, y + h / 2
            det.bbox.size_x, det.bbox.size_y = w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = name, f['score']
            det.results.append(hyp)
            out.detections.append(det)
        self.pub.publish(out)

        if not self.publish_image:
            self.count_frame(names)
            return
        annotated = self.detector.draw(bgr, faces, labels)
        for f, name in zip(faces, names):        # les inconnus encadrés en rouge
            if name == UNKNOWN:
                x, y, w, h = (int(v) for v in f['box'])
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(annotated, f'{self.fps:.0f} img/s - {len(faces)} visage(s)', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        self.pub_image.publish(bgr_to_image(annotated, msg.header))
        self.count_frame(names)

    def count_frame(self, names):
        """Bilan toutes les 5 secondes."""
        self.seen.update(names)
        self.frames += 1
        elapsed = time.time() - self.t0
        if elapsed >= 5.0:
            self.fps = self.frames / elapsed
            vus = ', '.join(sorted(self.seen)) or 'personne'
            self.get_logger().info(f'{self.fps:.1f} images/s | vu : {vus}')
            self.frames, self.t0, self.seen = 0, time.time(), set()


def main(args=None):
    rclpy.init(args=args)
    node = FaceDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
