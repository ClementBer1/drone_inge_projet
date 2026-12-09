"""Lance un ESSAIM de drones : chaque drone vole et cartographie de son côté.

Utilisation (3 terminaux) :
    1) bash ~/drone_inge_projet/scripts/lancer_essaim_px4.sh 3      (Gazebo + 3 PX4)
    2) ros2 launch drone_basics swarm.launch.py nb_drones:=3        (À BORD des drones)
    3) ros2 launch drone_basics sol.launch.py nb_drones:=3          (STATION AU SOL + radio)
Une seule fois avant : bash ~/drone_inge_projet/scripts/preparer_essaim_px4.sh

À bord de chaque drone : capteurs, carte d'obstacles, brouillard ET gestionnaire de
missions (le drone est autonome ; il reçoit ses ordres du sol par la radio simulée).

Drone n (n = 1..nb_drones) = instance PX4 n, espace de noms /uav_n :
    /uav_n/fmu/...          topics PX4
    /uav_n/drone/odom ...   topics du projet
    /uav_n/mission/...      ordres et état des missions
    /uav_n/tf               son arbre TF (odom = son point de décollage)
Chaque drone a sa carte : maps/carte_obstacles_uav_n.npz, maps/brouillard_uav_n.npz.

Options :
    nb_drones:=3            nombre de drones
    with_detection:=true    réactive YOLO sur chaque drone (désactivé par défaut :
                            1 détecteur par drone, trop lourd pour le PC)
    detection_rate:=2.0     images analysées par seconde et par drone
    Par défaut l'essaim est ALLÉGÉ : seulement le vol, l'évitement d'obstacles, la carte
    d'évitement et le brouillard de guerre de chaque drone. Pour réactiver :
    with_map:=true          OctoMap (carte 3D) de chaque drone
    with_analysis:=true     visages, personnes, cible désignée en FPV, filtre de Kalman
    with_gui:=true          carte 2D + vue FPV de CHAQUE drone (2 fenêtres par drone)
    link_timeout:=30.0      s sans nouvelles du sol en vol -> retour vers la base
    with_mission:=false     sans gestionnaire de missions à bord
    with_agent:=false       si un agent Micro XRCE-DDS tourne déjà (un seul pour tous)
    depth_scoped:=false     modèle PX4 non corrigé : NE marche PAS à plusieurs drones
    world:=baylands         monde Gazebo
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from drone_basics.launch_drone import drone_actions

ALTITUDE_STEP = 2.0   # m : altitudes par défaut décalées (4, 6, 8 m...) entre les drones


def value(context, name):
    return LaunchConfiguration(name).perform(context)


def true(context, name):
    return value(context, name).lower() in ('true', '1', 'yes')


def the_drones(context):
    config_dir = os.path.join(get_package_share_directory('drone_basics'), 'config')
    n = int(value(context, 'nb_drones'))
    actions = [LogInfo(msg=f'Essaim : {n} drone(s), espaces de noms '
                           + ', '.join(f'/uav_{i}' for i in range(1, n + 1)))]
    for i in range(1, n + 1):
        actions += drone_actions(
            i, config_dir, world=value(context, 'world'),
            sim_time=true(context, 'use_sim_time'), cameras=true(context, 'with_cameras'),
            octomap=true(context, 'with_map'), detection=true(context, 'with_detection'),
            gui=true(context, 'with_gui'), sigma_accel=float(value(context, 'sigma_accel')),
            detection_rate=float(value(context, 'detection_rate')),
            depth_scoped=true(context, 'depth_scoped'), analysis=true(context, 'with_analysis'),
            mission=true(context, 'with_mission'), altitude=4.0 + ALTITUDE_STEP * (i - 1),
            link_timeout=float(value(context, 'link_timeout')))
    return actions


def generate_launch_description():
    args = [
        ('nb_drones', '3', 'Nombre de drones (instances PX4 1..n)'),
        ('with_agent', 'true', "Lancer l'agent Micro XRCE-DDS (un seul pour tous les drones)"),
        ('with_cameras', 'true', 'Lancer le pont Gazebo des caméras'),
        ('with_map', 'false', 'Lancer la cartographie 3D OctoMap de chaque drone (lourd)'),
        ('with_analysis', 'false', 'Visages, personnes, cibles, Kalman sur chaque drone (lourd)'),
        ('with_detection', 'false', 'Lancer la détection YOLO de chaque drone (lourd)'),
        ('detection_rate', '2.0', 'Images analysées par seconde et par drone'),
        ('with_gui', 'false', 'Carte 2D + vue FPV de chaque drone'),
        ('use_sim_time', 'true', "Utiliser l'horloge de Gazebo (simulation)"),
        ('sigma_accel', '0.5', 'Bruit accéléromètre du filtre de Kalman (m/s²)'),
        ('world', 'baylands', 'Nom du monde Gazebo'),
        ('with_mission', 'true', 'Gestionnaire de missions à bord de chaque drone'),
        ('link_timeout', '30.0', 's sans nouvelles du sol avant de revenir vers la base'),
        ('depth_scoped', 'true', 'Profondeur sur un topic propre à chaque drone'),
    ]
    agent = ExecuteProcess(cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'], output='log',
                           condition=IfCondition(LaunchConfiguration('with_agent')))
    clock_bridge = Node(package='ros_gz_bridge', executable='parameter_bridge',
                        name='clock_bridge',
                        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
                        output='screen', condition=IfCondition(LaunchConfiguration('use_sim_time')))
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=d, description=t) for n, d, t in args]
        + [agent, clock_bridge, OpaqueFunction(function=the_drones)])
