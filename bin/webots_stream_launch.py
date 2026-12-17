"""turtlebot3_lime_webots の robot_launch.py を、Webots のストリーミングを有効にして起動するラッパー。

環境変数:
  WEBOTS_STREAM  ストリーミングモード (w3d / mjpeg, 既定: w3d)
  WEBOTS_PORT    ストリーミングの TCP ポート (既定: 1234)

使用例: ros2 launch ~/bin/webots_stream_launch.py world:=sim_house.wbt
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from webots_ros2_driver.webots_launcher import WebotsLauncher

_original_init = WebotsLauncher.__init__


def _init_with_stream(self, *args, **kwargs):
    kwargs.setdefault('stream', os.environ.get('WEBOTS_STREAM', 'w3d'))
    kwargs.setdefault('port', os.environ.get('WEBOTS_PORT', '1234'))
    _original_init(self, *args, **kwargs)


# robot_launch.py は同じプロセス内で読み込まれるので、ここでの差し替えが効く
WebotsLauncher.__init__ = _init_with_stream


def generate_launch_description():
    robot_launch = os.path.join(
        get_package_share_directory('turtlebot3_lime_webots'), 'launch', 'robot_launch.py')
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(robot_launch)),
    ])
