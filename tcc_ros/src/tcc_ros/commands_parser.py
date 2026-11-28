#!/usr/bin/env python
"""
This script is based on the paper, "The Conversation is the Command: Interacting with Real-World Autonomous Robots Through Natural Language": https://doi.org/10.1145/3610978.3640723
Its usage is subject to the  Creative Commons Attribution International 4.0 License.
"""
import os

import rospkg
import rospy

from tcc_ironl.commands_parser import DEFAULT_SPEEDS, load_patterns
from tcc_ironl.commands_parser import CommandParser as _CommandParser


class CommandParser(_CommandParser):
    """ROS wrapper: patterns from tcc_ros/config, speeds from the parameter server."""

    def __init__(self, action_executor):
        package_path = rospkg.RosPack().get_path('tcc_ros')
        super().__init__(
            action_executor,
            patterns=load_patterns(os.path.join(package_path, 'config', 'action_dictionary.json')),
            speeds={k: rospy.get_param(f"speeds/{k}", v) for k, v in DEFAULT_SPEEDS.items()},
        )
