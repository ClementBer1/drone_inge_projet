"""Lance tout le projet drone en une seule commande.

Utilisation :
    ros2 launch drone_basics drone.launch.py
Puis, dans un autre terminal, lancer PX4 :
    cd ~/PX4-Autopilot && PX4_GZ_WORLD=baylands make px4_sitl gz_x500_depth

Options :
    with_agent:=false     seulement si un agent Micro XRCE-DDS tourne déjà ailleurs
    with_cameras:=false   sans le pont des caméras (plus léger, pas de carte)
    with_map:=false       sans la cartographie 3D OctoMap
    with_analysis:=false  sans visages, personnes, cibles ni Kalman (plus léger)
    use_sim_time:=false   sur un vrai drone (horloge du PC au lieu de celle de Gazebo)
    sigma_accel:=1.0      réglage du filtre de Kalman
    depth_scoped:=true    si le modèle PX4 a été corrigé par scripts/preparer_essaim_px4.sh

Pour ajouter un nœud : une ligne dans la liste NODES de drone_basics/launch_drone.py.
Pour plusieurs drones : swarm.launch.py.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from drone_basics.launch_drone import drone_actions


def true(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ('true', '1', 'yes')


def the_drone(context):
    """Un seul drone : instance PX4 0, sans espace de noms (topics /fmu/..., /drone/...)."""
    return drone_actions(
        0, os.path.join(get_package_share_directory('drone_basics'), 'config'),
        world=LaunchConfiguration('world').perform(context),
        sim_time=true(context, 'use_sim_time'), cameras=true(context, 'with_cameras'),
        octomap=true(context, 'with_map'), detection=true(context, 'with_detection'),
        gui=true(context, 'with_gui'),
        sigma_accel=float(LaunchConfiguration('sigma_accel').perform(context)),
        depth_scoped=true(context, 'depth_scoped'), analysis=true(context, 'with_analysis'))


def generate_launch_description():
    sim_time = LaunchConfiguration('use_sim_time')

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
        DeclareLaunchArgument('with_analysis', default_value='true',
                              description='Analyse : visages, personnes, cibles, Kalman'),
        DeclareLaunchArgument('world', default_value='baylands',
                              description='Nom du monde Gazebo (PX4_GZ_WORLD)'),
        DeclareLaunchArgument('depth_scoped', default_value='false',
                              description='Profondeur sur un topic propre au drone '
                                          '(modèle corrigé par preparer_essaim_px4.sh)'),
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

    return LaunchDescription(arguments + [agent, clock_bridge, OpaqueFunction(function=the_drone)])
