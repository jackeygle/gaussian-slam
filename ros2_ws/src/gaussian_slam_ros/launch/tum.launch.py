"""ros2 launch gaussian_slam_ros tum.launch.py recording:=/path/to/fr3_walking_xyz [rviz:=true] [remove_people:=false]"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration as L, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    a = dict(recording="", rate="1.0", frames="0", remove_people="true", rviz="false", out="", seed="0", load_map="", save_map=""); n = dict(package="gaussian_slam_ros", output="screen", prefix="python")
    typed = lambda k, t: ParameterValue(L(k), value_type=t)
    score = Node(executable="score", parameters=[{"recording": typed("recording", str), "out": typed("out", str)}], **n)
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in a.items()] + [
        Node(executable="slam", parameters=[{"remove_people": typed("remove_people", bool), "seed": typed("seed", int), "load_map": typed("load_map", str), "save_map": typed("save_map", str)}], **n),
        Node(executable="player", parameters=[{"recording": typed("recording", str), "rate": typed("rate", float), "frames": typed("frames", int)}], **n), score,
        Node(package="rviz2", executable="rviz2", arguments=["-d", PathJoinSubstitution([FindPackageShare("gaussian_slam_ros"), "rviz", "slam.rviz"])], condition=IfCondition(L("rviz"))),
        RegisterEventHandler(OnProcessExit(target_action=score, on_exit=[EmitEvent(event=Shutdown(reason="recording scored"))]))])
