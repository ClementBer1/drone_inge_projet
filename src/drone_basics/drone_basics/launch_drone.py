"""Briques de lancement communes à drone.launch.py (1 drone) et swarm.launch.py (essaim).

Un drone = une instance PX4 n (lancée avec `px4 -i n`) :
  - ses topics PX4 sont sous /uav_n/fmu/... (sous /fmu/... pour l'instance 0) :
    c'est le nom que PX4 choisit lui-même (journal : « rt/uav_1/fmu/out/... ») ;
  - son identifiant MAVLink est n + 1 (paramètre target_system des missions) ;
  - son modèle Gazebo s'appelle x500_depth_n.
Tous les nœuds du drone tournent dans l'espace de noms /uav_n : leurs topics relatifs
(drone/odom, mission/status...) deviennent /uav_n/drone/odom, /uav_n/mission/status...
Chaque drone a aussi SON arbre TF (/uav_n/tf) avec les noms habituels odom, base_link,
camera_link : son repère odom part de SON point de décollage, il construit SA carte.

Pour ajouter un nœud à chaque drone : une ligne dans BASE_NODES ou ANALYSIS_NODES.
"""

import os
import tempfile

import yaml
from launch.actions import GroupAction
from launch_ros.actions import Node, PushRosNamespace, SetRemap

# ---------- Les nœuds du projet : (nom de l'exécutable, paramètres) ----------
# BASE : indispensables au vol, à l'évitement d'obstacles et aux postes de pilotage.
BASE_NODES = [
    ('imu_reader', {}),
    ('gps_reader', {}),
    ('battery_reader', {}),
    ('odometry_reader', {}),
    ('cloud_filter', {'step': 4, 'min_range': 0.3}),
]
# ANALYSE : personnes, visages, cibles, filtre de Kalman. Gourmands ; désactivables
# (with_analysis:=false) quand le PC n'arrive pas à suivre, en essaim surtout.
ANALYSIS_NODES = [
    ('kalman_node', {}),                       # sigma_accel ajouté au lancement
    ('object_locator', {'classes': 'person,car,truck', 'max_yaw_rate': 1.2}),
    ('face_detector', {'image_topic': 'drone/camera/image_raw', 'publish_image': False}),
    ('person_identifier', {}),
    ('target_tracker', {}),
]
NODES = BASE_NODES + ANALYSIS_NODES

# ---------- Position de la caméra OAK-D Lite sur le drone x500_depth ----------
# Repère du drone (base_link) : x vers l'avant, y vers la gauche, z vers le haut.
# Valeurs tirées du modèle PX4 : support de caméra (0.12, 0.03, 0.242)
# + capteurs dans la caméra (0.01233, -0.03, 0.01878).
CAMERA_X, CAMERA_Y, CAMERA_Z = 0.13233, 0.0, 0.26078


def yaml_params(path, node_name):
    """Réglages d'un nœud lus dans un fichier YAML de ROS, sous forme de dictionnaire.

    Un fichier « mission_manager: ros__parameters: ... » ne vise que le nœud
    /mission_manager : dans un espace de noms (/uav_1/mission_manager), ROS l'ignorerait.
    En passant le dictionnaire, les réglages s'appliquent quel que soit l'espace de noms.
    """
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get(node_name, {}).get('ros__parameters', {})


def namespace(instance):
    """Espace de noms ROS de l'instance PX4 n, comme PX4 le choisit (uav_n) : '' pour 0."""
    return f'uav_{instance}' if instance > 0 else ''


def bridge_config(world, instance, depth_scoped):
    """Écrit la configuration du pont Gazebo -> ROS 2 des caméras d'un drone.

    Caméra couleur IMX214 : topic Gazebo propre à chaque modèle (x500_depth_n).
    Caméra de profondeur : le modèle PX4 d'origine publie sur /depth_camera, le MÊME
    topic pour tous les drones. scripts/preparer_essaim_px4.sh corrige le modèle ;
    la profondeur arrive alors sur un topic propre à chaque drone (depth_scoped=True).
    Vérifier les noms côté Gazebo avec :  gz topic -l
    """
    sensor = f'/world/{world}/model/x500_depth_{instance}/link/camera_link/sensor'
    depth = f'{sensor}/StereoOV7251/depth_image' if depth_scoped else '/depth_camera'
    topics = [
        # (topic ROS relatif, topic Gazebo, type ROS, type Gazebo)
        ('drone/camera/image_raw', f'{sensor}/IMX214/image',
         'sensor_msgs/msg/Image', 'gz.msgs.Image'),
        ('drone/camera/camera_info', f'{sensor}/IMX214/camera_info',
         'sensor_msgs/msg/CameraInfo', 'gz.msgs.CameraInfo'),
        ('drone/depth/image', depth, 'sensor_msgs/msg/Image', 'gz.msgs.Image'),
        ('drone/depth/points', f'{depth}/points',
         'sensor_msgs/msg/PointCloud2', 'gz.msgs.PointCloudPacked'),
    ]
    config = [{'ros_topic_name': r, 'gz_topic_name': g, 'ros_type_name': rt,
               'gz_type_name': gt, 'direction': 'GZ_TO_ROS'} for r, g, rt, gt in topics]
    fd, path = tempfile.mkstemp(prefix=f'pont_cameras_{instance}_', suffix='.yaml')
    with os.fdopen(fd, 'w') as f:
        yaml.safe_dump(config, f)
    return path


def in_namespace(ns, actions):
    """Regroupe des actions dans l'espace de noms ns, avec un arbre TF propre au drone."""
    if not ns:
        return actions
    return [GroupAction([PushRosNamespace(ns),
                         SetRemap('/tf', 'tf'), SetRemap('/tf_static', 'tf_static'),
                         *actions])]


def drone_actions(instance, config_dir, world='baylands', sim_time=True, cameras=True,
                  octomap=True, detection=True, gui=False, sigma_accel=0.5,
                  detection_rate=5.0, depth_scoped=False, analysis=True, mission=False,
                  altitude=None, link_timeout=0.0):
    """Toutes les actions de lancement d'UN drone (sans l'agent ni l'horloge, communs).

    mission=True : le gestionnaire de missions tourne À BORD du drone (essaim avec station
    au sol) ; il reçoit ses ordres par la radio et surveille la liaison (link_timeout s).
    """
    sim = {'use_sim_time': sim_time}
    actions = []

    if cameras:
        # Le pont Gazebo -> ROS 2 des caméras du drone
        actions.append(Node(
            package='ros_gz_bridge', executable='parameter_bridge', name='camera_bridge',
            parameters=[{'config_file': bridge_config(world, instance, depth_scoped)}, sim],
            output='screen'))

    # Position fixe de la caméra sur le drone : base_link -> camera_link
    actions.append(Node(
        package='tf2_ros', executable='static_transform_publisher', name='camera_tf',
        arguments=['--x', str(CAMERA_X), '--y', str(CAMERA_Y), '--z', str(CAMERA_Z),
                   '--frame-id', 'base_link', '--child-frame-id', 'camera_link'],
        parameters=[sim]))

    if octomap:
        # Cartographie 3D : outil existant, réglé par config/octomap.yaml
        actions.append(Node(
            package='octomap_server', executable='octomap_server_node', name='octomap_server',
            parameters=[yaml_params(os.path.join(config_dir, 'octomap.yaml'),
                                    'octomap_server'), sim],
            remappings=[('cloud_in', 'drone/depth/points_filtered')],
            output='screen'))

    if detection:
        # Détection de personnes et d'objets (YOLO) : gourmand en calcul
        actions.append(Node(
            package='drone_basics', executable='yolo_detector', name='yolo_detector',
            prefix='nice -n 10 taskset -c 0,1',
            additional_env={'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
            parameters=[{'confidence': 0.4, 'max_rate': float(detection_rate),
                         'publish_image': False}, sim],
            output='screen'))

    if gui:
        # Carte 2D des missions et vue FPV du drone
        for name in ('mission_map', 'fpv_view'):
            actions.append(Node(package='drone_basics', executable=name, name=name,
                                parameters=[sim], output='screen'))

    # Les nœuds du projet
    for name, params in (NODES if analysis else BASE_NODES):
        if name == 'kalman_node':
            params = {**params, 'sigma_accel': float(sigma_accel)}
        actions.append(Node(package='drone_basics', executable=name, name=name,
                            parameters=[params, sim], output='screen'))

    if mission:
        actions.append(mission_manager(instance, os.path.join(config_dir, 'mission_manager.yaml'),
                                       sim, altitude, link_timeout))

    return in_namespace(namespace(instance), actions)


def mission_manager(instance, mission_config, sim, altitude=None, link_timeout=0.0):
    """Le gestionnaire de missions d'un drone (target_system = identifiant MAVLink n + 1)."""
    params = [yaml_params(mission_config, 'mission_manager'), sim,
              {'target_system': instance + 1, 'link_timeout': float(link_timeout)}]
    if altitude is not None:
        params.append({'altitude': float(altitude)})
    return Node(package='drone_basics', executable='mission_manager', name='mission_manager',
                parameters=params, output='screen')


def pilot_actions(instance, mission_config, sim_time=True, station=True, altitude=None):
    """Le gestionnaire de missions (et le poste de pilotage) d'UN drone."""
    sim = {'use_sim_time': sim_time}
    actions = [mission_manager(instance, mission_config, sim, altitude)]
    if station:
        station_params = [sim] + ([{'altitude': float(altitude)}] if altitude is not None else [])
        actions.append(Node(package='drone_basics', executable='ground_station',
                            name='ground_station', parameters=station_params, output='screen'))
    return in_namespace(namespace(instance), actions)
