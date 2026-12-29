from glob import glob
from setuptools import setup

name = "gaussian_slam_ros"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", ["resource/" + name]), ("share/" + name, ["package.xml"]),
                  ("share/" + name + "/launch", glob("launch/*.py")), ("share/" + name + "/rviz", glob("rviz/*.rviz"))],
      entry_points={"console_scripts": ["slam = gaussian_slam_ros.slam_node:main", "player = gaussian_slam_ros.tum_player:main", "score = gaussian_slam_ros.score_node:main"]})
