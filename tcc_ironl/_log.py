"""Logging that goes to rosout inside a ROS node and to ``logging`` elsewhere."""

import logging

_logger = logging.getLogger("tcc_ironl")


def _rospy():
    try:
        import rospy  # type: ignore

        if rospy.core.is_initialized():
            return rospy
    except Exception:  # rospy missing or not initialised
        pass
    return None


def loginfo(msg: str) -> None:
    ros = _rospy()
    ros.loginfo(msg) if ros else _logger.info(msg)


def logwarn(msg: str) -> None:
    ros = _rospy()
    ros.logwarn(msg) if ros else _logger.warning(msg)


def logerr(msg: str) -> None:
    ros = _rospy()
    ros.logerr(msg) if ros else _logger.error(msg)
