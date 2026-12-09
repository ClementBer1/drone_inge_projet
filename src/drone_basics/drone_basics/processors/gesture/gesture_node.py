"""Gestes de la main -> ordres pour le drone.

Entrée  : image_topic (par défaut /webcam/image_raw)
Sorties : /gestes/ordre   (std_msgs/String) : stop, suis_moi, decolle, atterris, photo,
                          retour_maison, va_haut, va_bas, va_gauche, va_droite
          /gestes/image   (image annotée : squelette de la main, geste, ordre)

Un ordre n'est publié que si le geste est tenu `hold` secondes (0,7 par défaut),
puis rien pendant `cooldown` secondes (2 par défaut).
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from drone_basics.common.image_utils import bgr_to_image, image_to_bgr
from drone_basics.processors.gesture.gestures import DEFAULT_MODEL, GestureFilter, GestureReader


class GestureNode(Node):
    def __init__(self):
        super().__init__('gesture_node')
        P = lambda name, default: self.declare_parameter(name, default).value
        topic = P('image_topic', '/webcam/image_raw')
        self.reader = GestureReader(P('model', DEFAULT_MODEL))
        self.filter = GestureFilter(hold=float(P('hold', 0.7)),
                                    cooldown=float(P('cooldown', 2.0)),
                                    min_score=float(P('min_score', 0.6)))
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, topic, self.on_image, qos)
        self.pub_cmd = self.create_publisher(String, '/gestes/ordre', 10)
        self.pub_image = self.create_publisher(Image, '/gestes/image', 10)
        self.t0 = time.time()
        self.last_cmd, self.last_cmd_t = None, 0.0
        self.get_logger().info(f'Gestes : écoute de {topic}')

    def on_image(self, msg):
        try:
            bgr = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warning(str(e), throttle_duration_sec=5.0)
            return
        t = time.time()
        hands = self.reader.read(bgr, (t - self.t0) * 1000)
        cmd = self.filter.update(t, hands)
        if cmd:
            self.pub_cmd.publish(String(data=cmd))
            self.get_logger().info(f'>>> Ordre : {cmd}')
            self.last_cmd, self.last_cmd_t = cmd, t
        shown = self.last_cmd if t - self.last_cmd_t < 2.0 else None
        self.pub_image.publish(bgr_to_image(self.reader.draw(bgr, hands, shown), msg.header))


def main(args=None):
    rclpy.init(args=args)
    node = GestureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
