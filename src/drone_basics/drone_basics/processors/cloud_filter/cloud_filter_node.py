"""Allège le nuage de points de la caméra de profondeur avant la cartographie.

Entrée  : /drone/depth/points           (640 x 480 = 307 200 points, ~4 Hz)
Sortie  : /drone/depth/points_filtered  (1 pixel sur `step` en ligne et en colonne)

Paramètres :
    step       : on garde 1 pixel sur step (4 -> 16 fois moins de points)
    min_range  : on jette les points plus proches (m), souvent du bruit ou le drone lui-même
    max_range  : on jette les points plus loin (m) ; 0 = pas de limite
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


def filter_points(xyz, step, min_range, max_range):
    """Sous-échantillonne et nettoie un nuage.

    xyz : tableau (H, W, 3) si le nuage est une image, sinon (N, 3).
    Retourne un tableau (M, 3) de float32.
    """
    if xyz.ndim == 3:
        xyz = xyz[::step, ::step]          # 1 ligne sur step, 1 colonne sur step
    else:
        xyz = xyz[::step * step]           # nuage en vrac : 1 point sur step²
    xyz = xyz.reshape(-1, 3)

    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]   # enlève inf et NaN (le ciel)

    distance = np.linalg.norm(xyz, axis=1)
    keep = distance >= min_range
    if max_range > 0:
        keep &= distance <= max_range
    return xyz[keep].astype(np.float32)


class CloudFilter(Node):
    def __init__(self):
        super().__init__('cloud_filter')
        self.step = int(self.declare_parameter('step', 4).value)
        self.min_range = float(self.declare_parameter('min_range', 0.3).value)
        self.max_range = float(self.declare_parameter('max_range', 0.0).value)

        self.sub = self.create_subscription(
            PointCloud2, '/drone/depth/points', self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(PointCloud2, '/drone/depth/points_filtered', 10)
        self.count = 0
        self.get_logger().info(f'Filtre prêt : 1 pixel sur {self.step}, '
                               f'distance min {self.min_range} m')

    def on_cloud(self, msg):
        # Lecture des coordonnées x, y, z sous forme de tableau numpy (N, 3)
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'))
        if msg.height > 1:                          # nuage organisé comme une image
            xyz = xyz.reshape(msg.height, msg.width, 3)

        points = filter_points(xyz, self.step, self.min_range, self.max_range)

        # Même en-tête (même repère camera_link, même date) : TF saura le placer
        out = point_cloud2.create_cloud_xyz32(msg.header, points)
        self.pub.publish(out)

        self.count += 1
        if self.count % 40 == 1:                    # un message de temps en temps
            self.get_logger().info(
                f'{msg.width * msg.height} points -> {len(points)} points')


def main(args=None):
    rclpy.init(args=args)
    node = CloudFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
