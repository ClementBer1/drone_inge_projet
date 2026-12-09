"""Webcam du PC -> topic ROS 2, pour tester la vision sans drone.

Sortie : /webcam/image_raw (sensor_msgs/Image, rgb8)

Paramètres :
    device  : numéro de la webcam (0 = /dev/video0)
    width, height, fps : format demandé à la webcam (elle peut en choisir un proche)
"""

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header

from drone_basics.common.image_utils import bgr_to_image


class WebcamReader(Node):
    def __init__(self):
        super().__init__('webcam_reader')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.device = int(P('device', 0))
        self.width, self.height = int(P('width', 640)), int(P('height', 480))
        self.fps = float(P('fps', 30.0))
        self.frame_id = P('frame_id', 'webcam')

        self.pub = self.create_publisher(Image, '/webcam/image_raw', 10)
        self.cap = None
        self.open_camera()
        self.create_timer(1.0 / self.fps, self.grab)

    def open_camera(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.get_logger().error(f'Webcam /dev/video{self.device} introuvable '
                                    f'(vérifier avec : ls /dev/video*)', throttle_duration_sec=5.0)
            return
        # MJPG : format compressé, permet 30 images/s même en USB 2
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap = cap
        self.get_logger().info(
            f'Webcam ouverte : {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
            f'{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} à {cap.get(cv2.CAP_PROP_FPS):.0f} img/s')

    def grab(self):
        if self.cap is None:
            self.open_camera()               # nouvel essai (webcam branchée après coup)
            return
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warning('Image non reçue de la webcam', throttle_duration_sec=5.0)
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame_id
        self.pub.publish(bgr_to_image(frame, header))

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WebcamReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
