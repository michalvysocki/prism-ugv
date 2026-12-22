import csv
from io import StringIO
from math import pi
from unittest.mock import Mock, patch

import pytest

from prism_ugv.export import Command, Odometry, Summary, read_motion, write_csv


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
