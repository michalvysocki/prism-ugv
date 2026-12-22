"""Export NavWareSet odometry with the latest available velocity command."""

import argparse
import csv
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import atan2, hypot, remainder, tau
from pathlib import Path
from statistics import median
from typing import TextIO

from mcap.exceptions import McapError
from mcap.reader import DecodedMessageTuple, McapReader, make_reader
from mcap_ros2.decoder import DecoderFactory

from prism_ugv.navwareset import CMD_VEL_TOPIC, TF_TOPIC, recording_start_time

MAX_COMMAND_AGE_NS = 300_000_000
POSITION_JUMP_M = 0.1
YAW_JUMP_RAD = 0.2
CSV_COLUMNS = (
    "scene_id",
    "scene_time_s",
    "odom_log_time_ns",
    "odom_header_stamp_ns",
    "odom_x_m",
    "odom_y_m",
    "odom_yaw_rad",
    "odom_dt_ms",
    "odom_gap_before",
    "odom_jump_before",
    "cmd_log_time_ns",
    "cmd_age_ms",
    "cmd_linear_x_mps",
    "cmd_angular_z_radps",
    "cmd_status",
)


@dataclass(frozen=True)
class Command:
    log_time: int
    linear_x: float
    angular_z: float


@dataclass(frozen=True)
class Odometry:
    log_time: int
    header_stamp: int
    x: float
    y: float
    yaw: float


def decode_command(record: DecodedMessageTuple) -> Command:
    twist = record.decoded_message
    return Command(record.message.log_time, twist.linear.x, twist.angular.z)


def decode_odometry(record: DecodedMessageTuple) -> Iterator[Odometry]:
    for tf in record.decoded_message.transforms:
        if (tf.header.frame_id, tf.child_frame_id) != ("odom", "base_link"):
            continue

        translation = tf.transform.translation
        q = tf.transform.rotation
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        stamp = tf.header.stamp.sec * 1_000_000_000 + tf.header.stamp.nanosec
        yield Odometry(
            record.message.log_time, stamp, translation.x, translation.y, yaw
        )


def read_motion(
    reader: McapReader, start_ns: int, end_ns: int | None
) -> tuple[list[Odometry], list[Command], Odometry | None]:
    states: list[Odometry] = []
    commands: list[Command] = []
    prior_command = next(
        reader.iter_decoded_messages(
            topics=(CMD_VEL_TOPIC,), ending_before=start_ns, reverse=True
        ),
        None,
    )
    if prior_command is not None:
        commands.append(decode_command(prior_command))

    prior_states = (
        state
        for record in reader.iter_decoded_messages(
            topics=(TF_TOPIC,), ending_before=start_ns, reverse=True
        )
        for state in decode_odometry(record)
    )
    previous_state = next(prior_states, None)
    prior_states.close()

    for record in reader.iter_decoded_messages(
        topics=(TF_TOPIC, CMD_VEL_TOPIC), starting_at=start_ns, ending_before=end_ns
    ):
        if record.channel.topic == CMD_VEL_TOPIC:
            commands.append(decode_command(record))
        else:
            states.extend(decode_odometry(record))

    return states, commands, previous_state


def write_csv(
    output: TextIO,
    scene_id: str,
    origin_ns: int,
    states: list[Odometry],
    commands: list[Command],
    previous_state: Odometry | None,
) -> None:
    command_times = [command.log_time for command in commands]
    intervals = [
        current.log_time - previous.log_time for previous, current in pairwise(states)
    ]
    gap_threshold = 3 * median(intervals) if intervals else None

    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for state in states:
        index = bisect_right(command_times, state.log_time) - 1
        candidate = commands[index] if index >= 0 else None
        age = state.log_time - candidate.log_time if candidate is not None else None
        if age is None:
            status = "missing"
        elif age > MAX_COMMAND_AGE_NS:
            status = "stale"
        else:
            status = "matched"
        accepted = candidate if status == "matched" else None

        dt = None
        jump_before = False
        if previous_state is not None:
            dt = state.log_time - previous_state.log_time
            distance = hypot(state.x - previous_state.x, state.y - previous_state.y)
            yaw_delta = remainder(state.yaw - previous_state.yaw, tau)
            jump_before = distance > POSITION_JUMP_M or abs(yaw_delta) > YAW_JUMP_RAD
        previous_state = state
        gap_before = dt is None or (gap_threshold is not None and dt > gap_threshold)
        writer.writerow(
            {
                "scene_id": scene_id,
                "scene_time_s": f"{(state.log_time - origin_ns) / 1e9:.9f}",
                "odom_log_time_ns": state.log_time,
                "odom_header_stamp_ns": state.header_stamp,
                "odom_x_m": state.x,
                "odom_y_m": state.y,
                "odom_yaw_rad": state.yaw,
                "odom_dt_ms": None if dt is None else f"{dt / 1e6:.6f}",
                "odom_gap_before": "true" if gap_before else "false",
                "odom_jump_before": "true" if jump_before else "false",
                "cmd_log_time_ns": candidate.log_time
                if candidate is not None
                else None,
                "cmd_age_ms": None if age is None else f"{age / 1e6:.6f}",
                "cmd_linear_x_mps": accepted.linear_x if accepted is not None else None,
                "cmd_angular_z_radps": accepted.angular_z
                if accepted is not None
                else None,
                "cmd_status": status,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="path to a local NavWareSet MCAP")
    parser.add_argument(
        "--output", type=Path, required=True, help="path for the new CSV"
    )
    parser.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="half-open window in whole seconds from the first MCAP log_time",
    )
    args = parser.parse_args()
    if args.window and not 0 <= args.window[0] < args.window[1]:
        parser.error("--window requires 0 <= START < END")

    try:
        with args.path.open("rb") as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            origin_ns = recording_start_time(reader)
            start_ns = origin_ns
            end_ns = None
            if args.window:
                start, end = args.window
                start_ns += start * 1_000_000_000
                end_ns = origin_ns + end * 1_000_000_000
            states, commands, previous_state = read_motion(reader, start_ns, end_ns)

        if not states:
            raise McapError("selected range contains no odom -> base_link transforms")

        with args.output.open("x", encoding="utf-8", newline="") as output:
            write_csv(
                output, args.path.stem, origin_ns, states, commands, previous_state
            )
    except (McapError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Wrote {len(states):,} odometry samples to {args.output}")


if __name__ == "__main__":
    main()
