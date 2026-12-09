"""Vision sur la webcam du PC : visages (détection + reconnaissance) et gestes.

Utilisation :
    ros2 launch drone_basics faces.launch.py
    ros2 run rqt_image_view rqt_image_view /faces/image     (visages)
    ros2 run rqt_image_view rqt_image_view /gestes/image    (gestes)
    ros2 topic echo /gestes/ordre                           (ordres donnés)

Options :
    device:=1                       autre webcam (/dev/video1)
    with_faces:=false               sans les visages
    with_gestures:=false            sans les gestes
    with_webcam:=false image_topic:=/drone/camera/image_raw     sur la caméra du drone
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    topic = LaunchConfiguration('image_topic')
    return LaunchDescription([
        DeclareLaunchArgument('device', default_value='0', description='Numéro de la webcam'),
        DeclareLaunchArgument('with_webcam', default_value='true',
                              description='Lancer la webcam du PC'),
        DeclareLaunchArgument('with_faces', default_value='true', description='Visages'),
        DeclareLaunchArgument('with_gestures', default_value='true', description='Gestes'),
        DeclareLaunchArgument('image_topic', default_value='/webcam/image_raw',
                              description='Images à analyser'),
        Node(package='drone_basics', executable='webcam_reader', name='webcam_reader',
             parameters=[{'device': LaunchConfiguration('device')}], output='screen',
             condition=IfCondition(LaunchConfiguration('with_webcam'))),
        Node(package='drone_basics', executable='face_detector', name='face_detector',
             parameters=[{'image_topic': topic}], output='screen',
             condition=IfCondition(LaunchConfiguration('with_faces'))),
        Node(package='drone_basics', executable='gesture_node', name='gesture_node',
             parameters=[{'image_topic': topic}], output='screen',
             condition=IfCondition(LaunchConfiguration('with_gestures'))),
    ])
