"""Conversions entre sensor_msgs/Image et tableaux numpy (sans cv_bridge).

OpenCV range les couleurs dans l'ordre BGR (bleu, vert, rouge) ; ROS utilise surtout rgb8.
"""
import numpy as np
from sensor_msgs.msg import Image


def image_to_bgr(msg):
    """sensor_msgs/Image (rgb8 ou bgr8) -> tableau numpy (H, W, 3) en BGR."""
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'encodage non géré : {msg.encoding}')
    # Une ligne de l'image occupe msg.step octets (parfois un peu plus que width * 3)
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == 'rgb8':
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def bgr_to_image(bgr, header, encoding='rgb8'):
    """Tableau numpy BGR -> sensor_msgs/Image (rgb8 par défaut)."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = bgr.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    data = bgr[:, :, ::-1] if encoding == 'rgb8' else bgr
    msg.data = np.ascontiguousarray(data).tobytes()
    return msg
