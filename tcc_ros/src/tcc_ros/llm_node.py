#!/usr/bin/env python
"""
This script is based on the paper, "The Conversation is the Command: Interacting with Real-World Autonomous Robots Through Natural Language": https://doi.org/10.1145/3610978.3640723
Its usage is subject to the  Creative Commons Attribution International 4.0 License.
"""
from typing import Any, Dict

import rospy

from tcc_ironl.interface import LLMInterface as _LLMInterface


class LLMInterface(_LLMInterface):
    """ROS wrapper: reads the models/* parameters loaded from config.yaml."""

    def __init__(self, api_key: str, destinations: Dict[str, Any]):
        super().__init__(
            api_key=api_key,
            destinations=destinations,
            provider=rospy.get_param("models/llm_provider", "openai"),
            model_name=rospy.get_param("models/llm_name", "") or None,
            max_tokens=rospy.get_param("models/llm_max_tokens", 500),
            temperature=rospy.get_param("models/llm_temperature", 0),
            endpoint=rospy.get_param("models/llm_endpoint", "") or None,
            timeout=rospy.get_param("models/llm_timeout_seconds", 30),
        )
