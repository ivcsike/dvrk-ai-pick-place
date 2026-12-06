"""Mindent elindito launch fajl.

Peldak:
  # dVRK nelkul, a beepitett fake PSM-mel (gyors kiprobalas):
  ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake

  # a valodi dVRK kinematikai szimulatorral (dvrk_model csomag kell hozza):
  ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=dvrk

Argumentumok:
  sim          fake | dvrk | none  (alap: fake; none = a dVRK-t kulon inditod)
  arm          pl. PSM1            (alap: PSM1)
  generation   Classic | Si        (alap: Classic, csak sim:=dvrk eseten)
  rviz         true | false        (sajat RViz konfig inditasa, alap: true)
  cp_msg_type  auto | pose | transform  (alap: auto)
  llm          true | false        (termeszetes nyelvu vezerles, Ollama kell; alap: false)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            LogInfo, OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

PKG = 'dvrk_interactive_marker'


def _setup(context):
    sim = context.launch_configurations['sim']
    arm = context.launch_configurations['arm']
    generation = context.launch_configurations['generation']
    use_rviz = context.launch_configurations['rviz'].lower() in ('true', '1', 'yes')
    cp_type = context.launch_configurations['cp_msg_type']
    use_llm = context.launch_configurations['llm'].lower() in ('true', '1', 'yes')

    share = get_package_share_directory(PKG)
    params = os.path.join(share, 'config', 'params.yaml')
    rviz_cfg = os.path.join(share, 'rviz', 'dvrk_marker.rviz')
    ns = '/' + arm
    base_frame = arm + '_base_link'
    # A valodi dVRK-nal a measured_cp pontja 1 cm-rel a csipesz hegye folott van
    # (meres: tf2_echo PSM1_base_link PSM1_tool_tip_link). A fake PSM-nel nincs eltolas.
    tcp_offset = [0.0, 0.0, -0.01] if sim in ('dvrk', 'none') else [0.0, 0.0, 0.0]
    common = {'psm_ns': ns, 'cp_msg_type': cp_type, 'tcp_offset': tcp_offset}

    actions = []

    if sim == 'dvrk':
        dvrk_launch = os.path.join(get_package_share_directory('dvrk_model'),
                                   'launch', 'arm.launch.py')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(dvrk_launch),
            launch_arguments={'arm': arm, 'generation': generation}.items()))
        actions.append(LogInfo(msg='>>> A dVRK konzolon nyomd meg a HOME gombot! <<<'))
    elif sim == 'fake':
        actions.append(Node(
            package=PKG, executable='fake_psm', name='fake_psm', output='screen',
            parameters=[params, {'psm_ns': ns, 'frame_id': base_frame}]))
    elif sim == 'none':
        actions.append(LogInfo(msg='sim:=none - a dVRK-t/PSM-et kulon kell elinditani.'))
    else:
        raise RuntimeError(f"Ismeretlen sim ertek: '{sim}' (fake, dvrk vagy none lehet)")

    # A 4. gyakorlat kamera frame-je (PSM1_base_link -> camera), hogy a
    # tananyag dummy targetjevel ossze lehessen vetni az eredmenyt.
    actions.append(Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='camera_tf', output='log',
        arguments=['--frame-id', base_frame, '--child-frame-id', 'camera',
                   '--x', '0.18', '--y', '0.03', '--z', '0.01',
                   '--roll', '2.70526034', '--pitch', '-0.78539816',
                   '--yaw', '-2.53072742']))

    actions.append(Node(
        package=PKG, executable='marker_server', name='dvrk_marker_server',
        output='screen',
        parameters=[params, common, {'frame_id': base_frame}]))

    actions.append(Node(
        package=PKG, executable='psm_pick_place', name='psm_pick_place',
        output='screen', parameters=[params, common]))

    # a betanitott RL pilota (ha nincs policy fajl, csak figyelmeztet)
    actions.append(Node(
        package=PKG, executable='rl_pilot', name='rl_pilot',
        output='screen', parameters=[params, common]))

    if use_llm:
        actions.append(Node(
            package=PKG, executable='nl_command_node', name='nl_command_node',
            output='screen', parameters=[params]))

    if use_rviz:
        actions.append(Node(
            package='rviz2', executable='rviz2', name='rviz2_dvrk_marker',
            arguments=['-d', rviz_cfg, '--fixed-frame', base_frame],
            output='log'))

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='fake',
                              description='fake: beepitett fake PSM, dvrk: dVRK szimulator'),
        DeclareLaunchArgument('arm', default_value='PSM1'),
        DeclareLaunchArgument('generation', default_value='Classic'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('cp_msg_type', default_value='auto'),
        DeclareLaunchArgument('llm', default_value='false',
                              description='true: nl_command_node (LLM) inditasa'),
        OpaqueFunction(function=_setup),
    ])