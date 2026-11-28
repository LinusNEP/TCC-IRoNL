import pytest

from tcc_ironl import CommandParser


@pytest.fixture(scope="module")
def parser():
    return CommandParser()


def actions(parser, text):
    return parser.parse_actions(text)


def test_forward_with_speed(parser):
    assert actions(parser, "Action 1: Move forward 1.5 meters at 0.2 m/s.") == [
        {"action": "FORWARD", "distance": 1.5, "speed": 0.2}
    ]


def test_multi_step_sequence(parser):
    out = actions(parser, "Action 1: Turn left 90 degrees.\nAction 2: Move forward 4 meters.\nAction 3: Navigate to the kitchen.")
    assert [a["action"] for a in out] == ["TURN_LEFT", "FORWARD", "NAVIGATE_TO_DESTINATION"]
    assert out[0]["angle"] == 90.0
    assert out[2]["destination_name"] == "kitchen"


def test_queries(parser):
    out = actions(parser, "Action 1: Describe surroundings.\nAction 2: Report orientation.\nAction 3: Report coordinates.")
    assert [a["action"] for a in out] == ["DESCRIBE_SURROUNDINGS", "REPORT_ORIENTATION", "REPORT_COORDINATES"]


def test_coordinates(parser):
    out = actions(parser, "Action 1: Go to coordinates x:0, y:3, z:0.")
    assert out[0]["action"] == "GO_TO_COORDINATES"
    assert out[0]["coordinates"] == {"x": 0.0, "y": 3.0, "z": 0.0}


def test_circle_uses_default_speed(parser):
    out = actions(parser, "Action 1: Move in a circle of radius 1 meter at 0.3 m/s.")
    assert out[0]["action"] == "CIRCULAR_MOTION"
    assert out[0]["radius"] == 1.0
    assert out[0]["angle"] == 360.0


@pytest.mark.parametrize("line", ["STOP.", "Stop all movement.", "Emergency stop!", "halt"])
def test_stop_variants(parser, line):
    assert actions(parser, f"Action 1: {line}") == [{"action": "STOP"}]


def test_stop_and_wait(parser):
    out = actions(parser, "Action 1: STOP.\nAction 2: Wait for 15 seconds.")
    assert out[0] == {"action": "STOP"}
    assert out[1] == {"action": "WAIT", "duration": 15.0}


def test_response_passthrough(parser):
    assert parser.parse_input({"type": "RESPONSE", "content": "I am TCC-Robo."}) == {
        "type": "RESPONSE", "content": "I am TCC-Robo."}


def test_custom_speeds():
    p = CommandParser(speeds={"default_linear_speed": 0.5})
    assert p.linear_speed == 0.5 and p.maximum_speed == 1.0


def test_navigate_around(parser):
    out = actions(parser, "Action 1: Navigate around the detected chair with 1.0m clearance")
    assert out == [{"action": "NAVIGATE_AROUND_OBJECT", "object_name": "chair", "clearance": 1.0}]
    out = actions(parser, "Action 1: Go around the coffee table")
    assert out[0]["action"] == "NAVIGATE_AROUND_OBJECT" and out[0]["object_name"] == "coffee table"
