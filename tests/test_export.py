import csv
from io import StringIO
from math import pi
from unittest.mock import Mock, patch

import pytest
from mcap_ros2.writer import Writer

from prism_ugv import export
from prism_ugv.export import Command, Odometry, Summary, read_motion, write_csv

TF_DEFINITION = """geometry_msgs/TransformStamped[] transforms
================================================================================
MSG: geometry_msgs/TransformStamped
std_msgs/Header header
string child_frame_id
geometry_msgs/Transform transform
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Transform
geometry_msgs/Vector3 translation
geometry_msgs/Quaternion rotation
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w"""


@pytest.mark.parametrize(
    "x, y, yaw, expected",
    [
        (0.03, 0.04, 0.05, "false"),
        (0.1, 0, 0.2, "false"),
        (0.08, 0.08, 0, "true"),
        (0, 0, -0.21, "true"),
    ],
)
def test_pose_change(x, y, yaw, expected):
    output = StringIO()
    states = [Odometry(0, 0, 0, 0, 0), Odometry(1, 1, x, y, yaw)]
    write_csv(output, "16", 0, states, [], None)
    first, second = csv.DictReader(output.getvalue().splitlines())
    assert first["odom_jump_before"] == "false"
    assert second["odom_jump_before"] == expected
    columns = list(first)
    assert columns[columns.index("odom_gap_before") + 1] == "odom_jump_before"


def test_yaw_wrap():
    output = StringIO()
    states = [Odometry(0, 0, 0, 0, pi - 0.01), Odometry(1, 1, 0, 0, -pi + 0.01)]
    write_csv(output, "16", 0, states, [], None)
    _, second = csv.DictReader(output.getvalue().splitlines())
    assert second["odom_jump_before"] == "false"


def test_jump_at_window_start():
    start = 1_000_000_000
    prior = Odometry(start - 10_000_000, 0, 1, 0, 0)
    current = Odometry(start, 0, 1.2, 0, 0)
    reader = Mock()
    reader.iter_decoded_messages.side_effect = [
        iter([]),
        iter([Mock()]),
        iter([Mock()]),
    ]
    with patch("prism_ugv.export.decode_odometry", side_effect=[[prior], [current]]):
        motion = read_motion(reader, start, None)

    output = StringIO()
    write_csv(output, "16", 0, *motion)
    (row,) = csv.DictReader(output.getvalue().splitlines())
    assert row["odom_dt_ms"] == "10.000000"
    assert row["odom_jump_before"] == "true"


def test_summary_counts_quality_problems():
    ms = 1_000_000
    states = [
        Odometry(0, 0, 0, 0, 0),
        Odometry(20 * ms, 0, 0, 0, 0),
        Odometry(40 * ms, 0, 1, 0, 0),
        Odometry(60 * ms, 0, 1, 0, 0),
        Odometry(460 * ms, 0, 1, 0, 0),
    ]
    commands = [Command(10 * ms, 0.5, 0)]
    summary = write_csv(StringIO(), "16", 0, states, commands, None)
    assert summary == Summary(
        samples=5,
        duration_s=0.46,
        jumps=1,
        gaps=1,
        missing=1,
        stale=1,
        max_dt_ms=400,
    )


def write_recording(path, *, damaged=False):
    transform = {
        "header": {"stamp": {"sec": 1, "nanosec": 0}, "frame_id": "odom"},
        "child_frame_id": "base_link",
        "transform": {
            "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }
    with path.open("wb") as stream:
        writer = Writer(stream)
        schema = writer.register_msgdef("tf2_msgs/msg/TFMessage", TF_DEFINITION)
        writer.write_message("/robot/tf", schema, {"transforms": [transform]}, 1, 1)
        writer.finish()
    if damaged:
        # Damage the compressed messages and keep the index at the end readable.
        data = bytearray(path.read_bytes())
        start = data.index(b"\x28\xb5\x2f\xfd")
        data[start + 6 : start + 40] = bytes(34)
        path.write_bytes(data)


def test_batch_export_survives_a_damaged_scene_and_sets_its_old_csv_aside(
    tmp_path, monkeypatch, capsys
):
    errors = StringIO()
    monkeypatch.setattr(export, "stderr", errors)
    monkeypatch.setattr(export, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(export, "SCENE_SPLITS", {"train": (15, 16)})
    write_recording(tmp_path / "15.mcap", damaged=True)
    write_recording(tmp_path / "16.mcap")
    odometry = tmp_path / "odometry"
    odometry.mkdir()
    (odometry / "15.csv").write_text("old")
    (odometry / "16.csv").write_text("old")

    assert export.export_all() == 1

    assert "scene 15" in errors.getvalue() and "15.csv.stale" in errors.getvalue()
    assert "   16 train" in capsys.readouterr().out
    assert sorted(path.name for path in odometry.iterdir()) == [
        "15.csv.stale",
        "16.csv",
    ]
    assert (odometry / "15.csv.stale").read_text() == "old"
    assert (odometry / "16.csv").read_text().startswith("scene_id,")
