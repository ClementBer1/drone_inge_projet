"""Lance tout le projet drone en une seule commande.

Utilisation :
    ros2 launch drone_basics drone.launch.py
Puis, dans un autre terminal, lancer PX4 :
    cd ~/PX4-Autopilot && PX4_GZ_WORLD=baylands make px4_sitl gz_x500_depth

Options :
    with_agent:=false     seulement si un agent Micro XRCE-DDS tourne déjà ailleurs
    with_cameras:=false   sans le pont des caméras (plus léger, pas de carte)
    with_map:=false       sans la cartographie 3D OctoMap
    use_sim_time:=false   sur un vrai drone (horloge du PC au lieu de celle de Gazebo)
    sigma_accel:=1.0      réglage du filtre de Kalman

Pour ajouter un nœud : une ligne dans la liste NODES ci-dessous.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# ---------- Les nœuds du projet : (nom de l'exécutable, paramètres) ----------
NODES = [
    # Capteurs
    ('imu_reader', {}),
    ('gps_reader', {}),
    ('battery_reader', {}),
    ('odometry_reader', {}),
    # Traitement
    ('kalman_node', {'sigma_accel': LaunchConfiguration('sigma_accel')}),
    ('cloud_filter', {'step': 4, 'min_range': 0.3}),
    ('object_locator', {'classes': 'person,car,truck', 'max_yaw_rate': 1.2}),
    ('face_detector', {'image_topic': '/drone/camera/image_raw', 'publish_image': False}),
    ('person_identifier', {}),
    ('target_tracker', {}),
]

# ---------- Position de la caméra OAK-D Lite sur le drone x500_depth ----------
# Repère du drone (base_link) : x vers l'avant, y vers la gauche, z vers le haut.
# Valeurs tirées du modèle PX4 : support de caméra (0.12, 0.03, 0.242)
# + capteurs dans la caméra (0.01233, -0.03, 0.01878).
CAMERA_X, CAMERA_Y, CAMERA_Z = 0.13233, 0.0, 0.26078


def generate_launch_description():
    sim_time = LaunchConfiguration('use_sim_time')
    config_dir = os.path.join(get_package_share_directory('drone_basics'), 'config')

    # Arguments qu'on peut changer au lancement, avec leur valeur par défaut
    arguments = [
        DeclareLaunchArgument('with_agent', default_value='true',
                              description="Lancer l'agent Micro XRCE-DDS"),
        DeclareLaunchArgument('with_cameras', default_value='true',
                              description='Lancer le pont Gazebo des caméras'),
        DeclareLaunchArgument('with_map', default_value='true',
                              description='Lancer la cartographie 3D OctoMap'),
        DeclareLaunchArgument('with_detection', default_value='true',
                              description='Lancer la détection YOLO'),
        DeclareLaunchArgument('with_gui', default_value='true',
                              description='Ouvrir la carte 2D des missions'),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="Utiliser l'horloge de Gazebo (simulation)"),
        DeclareLaunchArgument('sigma_accel', default_value='0.5',
                              description='Bruit accéléromètre du filtre de Kalman (m/s²)'),
    ]

    # L'agent n'est pas un nœud ROS : on le lance comme un simple programme
    agent = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        output='log',
        condition=IfCondition(LaunchConfiguration('with_agent')),
    )

    # L'horloge de Gazebo -> topic ROS /clock (seulement en simulation)
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen',
        condition=IfCondition(sim_time),
    )

    # Le pont Gazebo -> ROS 2 des caméras, configuré par config/gazebo_sensors.yaml
    camera_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='camera_bridge',
        parameters=[{'config_file': os.path.join(config_dir, 'gazebo_sensors.yaml'),
                     'use_sim_time': sim_time}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('with_cameras')),
    )

    # Position fixe de la caméra sur le drone : base_link -> camera_link
    camera_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_tf',
        arguments=['--x', str(CAMERA_X), '--y', str(CAMERA_Y), '--z', str(CAMERA_Z),
                   '--frame-id', 'base_link', '--child-frame-id', 'camera_link'],
        parameters=[{'use_sim_time': sim_time}],
    )

    # Cartographie 3D : outil existant, réglé par config/octomap.yaml
    octomap = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        parameters=[os.path.join(config_dir, 'octomap.yaml'), {'use_sim_time': sim_time}],
        remappings=[('cloud_in', '/drone/depth/points_filtered')],
        output='screen',
        condition=IfCondition(LaunchConfiguration('with_map')),
    )

    # Détection de personnes et d'objets (YOLO) : gourmand en calcul, désactivable
    detector = Node(
        package='drone_basics',
        executable='yolo_detector',
        prefix='nice -n 10 taskset -c 0,1',
        additional_env={'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
        name='yolo_detector',
        parameters=[{'confidence': 0.4, 'max_rate': 5.0, 'publish_image': False, 'use_sim_time': sim_time}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('with_detection')),
    )

    # Carte 2D des missions (vue de dessus), pour toutes les missions
    mission_map = Node(
        package='drone_basics',
        executable='mission_map',
        name='mission_map',
        parameters=[{'use_sim_time': sim_time}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('with_gui')),
    )

    # Vue FPV : la caméra du drone, les détections et la cible suivie
    fpv_view = Node(
        package='drone_basics',
        executable='fpv_view',
        name='fpv_view',
        parameters=[{'use_sim_time': sim_time}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('with_gui')),
    )

    # Chaque nœud du projet reçoit ses paramètres + use_sim_time
    nodes = [
        Node(package='drone_basics', executable=name, name=name,
             parameters=[params, {'use_sim_time': sim_time}], output='screen')
        for name, params in NODES
    ]

    return LaunchDescription(
        arguments + [agent, clock_bridge, camera_bridge, camera_tf, octomap, detector, mission_map, fpv_view] + nodes)
