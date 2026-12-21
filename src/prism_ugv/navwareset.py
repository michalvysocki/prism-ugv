"""Inspect the summary, timing, or an onboard window of a NavWareSet recording."""

import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from math import atan2, ceil, cos, isfinite, sin
from pathlib import Path
from statistics import median
from struct import error as StructError
from typing import Any, NamedTuple

from mcap.exceptions import McapError
from mcap.reader import DecodedMessageTuple, McapReader, make_reader
from mcap.summary import Summary
from mcap_ros2.decoder import DecoderFactory

CAMERA_TOPIC = "/robot/camera/color/image_raw"
LIDAR_TOPIC = "/robot/rslidar_points"
CMD_VEL_TOPIC = "/robot/cmd_vel"
TF_TOPIC = "/robot/tf"
MAP_TOPIC = "/robot/map"
AMCL_TOPIC = "/robot/amcl_pose"
ONBOARD_TOPICS = (CAMERA_TOPIC, LIDAR_TOPIC, CMD_VEL_TOPIC)
TIMING_TOPICS = (CAMERA_TOPIC, LIDAR_TOPIC, TF_TOPIC, CMD_VEL_TOPIC)


@dataclass
class TopicTiming:
    log_times: list[int] = field(default_factory=list)
    publish_times: list[int] = field(default_factory=list)
    header_times: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )
    header_minus_log: list[int] = field(default_factory=list)
    header_minus_publish: list[int] = field(default_factory=list)
    zero_stamps: int = 0

    def add_header(
        self, label: str, stamp: int, log_time: int, publish_time: int
    ) -> None:
        if stamp == 0:
            self.zero_stamps += 1
            return
        self.header_times[label].append(stamp)
        self.header_minus_log.append(stamp - log_time)
        self.header_minus_publish.append(stamp - publish_time)


def read_timing(reader: McapReader) -> dict[str, TopicTiming]:
    timing = {topic: TopicTiming() for topic in TIMING_TOPICS}
    for _, channel, message, decoded in reader.iter_decoded_messages(
        topics=TIMING_TOPICS, log_time_order=False
    ):
        topic = timing[channel.topic]
        log_time = message.log_time
        publish_time = message.publish_time
        topic.log_times.append(log_time)
        topic.publish_times.append(publish_time)

        if channel.topic == TF_TOPIC:
            for transform in decoded.transforms:
                header = transform.header
                label = f"{header.frame_id} -> {transform.child_frame_id}"
                stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
                topic.add_header(label, stamp, log_time, publish_time)
        elif (header := getattr(decoded, "header", None)) is not None:
            stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
            topic.add_header(header.frame_id, stamp, log_time, publish_time)
    return timing


def print_offsets(label: str, offsets: list[int]) -> None:
    if not offsets:
        print(f"  {label}: unavailable")
        return

    ordered = sorted(offsets)
    p95 = ordered[ceil(0.95 * len(ordered)) - 1]
    print(
        f"  {label} (ms): min {ordered[0] / 1e6:+.3f}, "
        f"median {median(ordered) / 1e6:+.3f}, p95 {p95 / 1e6:+.3f}, "
        f"max {ordered[-1] / 1e6:+.3f} (n={len(ordered):,})"
    )


def print_gaps(label: str, times: list[int]) -> None:
    ordered = sorted(set(times))
    if len(ordered) < 2:
        print(f"  {label}: {len(ordered)} distinct timestamp(s); no cadence")
        return

    intervals = [end - start for start, end in pairwise(ordered)]
    typical = median(intervals)
    threshold = 3 * typical
    largest_index = max(range(len(intervals)), key=intervals.__getitem__)
    gap_count = sum(interval > threshold for interval in intervals)
    duplicates = len(times) - len(ordered)
    backwards = sum(end < start for start, end in pairwise(times))
    print(
        f"  {label}: median interval {typical / 1e6:.3f} ms, "
        f"max {intervals[largest_index] / 1e6:.3f} ms at "
        f"+{(ordered[largest_index] - ordered[0]) / 1e9:.3f} s, "
        f"{gap_count:,} gaps > {threshold / 1e6:.3f} ms, "
        f"{duplicates:,} repeated timestamps, {backwards:,} backwards steps"
    )


def print_timing(timing: dict[str, TopicTiming]) -> None:
    print("Gaps use sorted distinct timestamps and a cutoff of 3x the median interval.")
    print("Max gap location is relative to that series' first timestamp.")
    print("Backwards steps use file order. Zero ROS stamps are counted and skipped.")
    for name, topic in timing.items():
        print(f"\n{name}: {len(topic.log_times):,} messages")
        if not topic.log_times:
            continue

        publish_minus_log = [
            publish - log for log, publish in zip(topic.log_times, topic.publish_times)
        ]
        print_offsets("publish_time - log_time", publish_minus_log)
        print_offsets("header.stamp - log_time", topic.header_minus_log)
        print_offsets("header.stamp - publish_time", topic.header_minus_publish)
        if topic.zero_stamps:
            print(f"  Zero header stamps: {topic.zero_stamps:,}")

        print_gaps("log_time", topic.log_times)
        if topic.log_times != topic.publish_times:
            print_gaps("publish_time", topic.publish_times)
        for label, times in sorted(topic.header_times.items()):
            print_gaps(f"header.stamp [{label}]", times)


def iter_onboard_window(
    reader: McapReader, start_ns: int, end_ns: int
) -> Iterator[DecodedMessageTuple]:
    """Yield every camera, LiDAR, and command record in [start_ns, end_ns)."""
    return reader.iter_decoded_messages(
        topics=ONBOARD_TOPICS, starting_at=start_ns, ending_before=end_ns
    )


def recording_start_time(reader: McapReader) -> int:
    summary = reader.get_summary()
    statistics = summary.statistics if summary else None
    if statistics is None or statistics.message_count == 0:
        raise McapError("window requires MCAP statistics with a recording start time")
    return statistics.message_start_time


class TimedPosition(NamedTuple):
    log_time: int
    xy: tuple[float, float]


def read_map_at(reader: McapReader, log_time: int) -> Any:
    """Return the most recent onboard map recorded at or before log_time."""
    record = next(
        reader.iter_decoded_messages(
            topics=(MAP_TOPIC,), ending_at=log_time, reverse=True
        ),
        None,
    )
    if record is None:
        raise McapError("no /robot/map was recorded by the start of the window")
    return record.decoded_message


def map_correction(transforms: list[Any], map_frame: str) -> Any:
    return next(
        (
            item.transform
            for item in reversed(transforms)
            if item.header.frame_id == map_frame and item.child_frame_id == "odom"
        ),
        None,
    )


def read_map_positions(
    reader: McapReader, start_ns: int, end_ns: int, map_frame: str
) -> tuple[list[TimedPosition], list[TimedPosition]]:
    """Read TF and AMCL positions in the map frame using corrections available at log_time."""
    correction = None
    for _, _, _, decoded in reader.iter_decoded_messages(
        topics=(TF_TOPIC,), ending_before=start_ns, reverse=True
    ):
        correction = map_correction(decoded.transforms, map_frame)
        if correction is not None:
            break

    tf_positions: list[TimedPosition] = []
    amcl_positions: list[TimedPosition] = []
    for _, channel, message, decoded in reader.iter_decoded_messages(
        topics=(TF_TOPIC, AMCL_TOPIC), starting_at=start_ns, ending_before=end_ns
    ):
        if channel.topic == AMCL_TOPIC:
            if decoded.header.frame_id != map_frame:
                raise McapError(
                    f"AMCL pose is outside the occupancy map frame {map_frame!r}"
                )
            position = decoded.pose.pose.position
            amcl_positions.append(
                TimedPosition(message.log_time, (position.x, position.y))
            )
            continue

        correction = map_correction(decoded.transforms, map_frame) or correction
        for item in decoded.transforms:
            if item.header.frame_id != "odom" or item.child_frame_id != "base_link":
                continue
            if correction is None:
                raise McapError(
                    f"{map_frame} -> odom unavailable at log_time {message.log_time}"
                )

            # Rotate the odom position into map before projecting to XY.
            q = correction.rotation
            norm_squared = q.x**2 + q.y**2 + q.z**2 + q.w**2
            if not isfinite(norm_squared) or norm_squared == 0:
                raise McapError(f"{map_frame} -> odom has an invalid quaternion")
            position = item.transform.translation
            offset = correction.translation
            cross_x = q.y * position.z - q.z * position.y
            cross_y = q.z * position.x - q.x * position.z
            cross_z = q.x * position.y - q.y * position.x
            scale = 2 / norm_squared
            x = (
                offset.x
                + position.x
                + scale * (q.w * cross_x + q.y * cross_z - q.z * cross_y)
            )
            y = (
                offset.y
                + position.y
                + scale * (q.w * cross_y + q.z * cross_x - q.x * cross_z)
            )
            tf_positions.append(TimedPosition(message.log_time, (x, y)))

    if not tf_positions or not amcl_positions:
        raise McapError(
            "window requires both odom -> base_link transforms and AMCL poses"
        )
    return tf_positions, amcl_positions


class PedestrianFrame(NamedTuple):
    log_time: int
    positions_xy: list[tuple[float, float]]


def read_pedestrian_positions(
    reader: McapReader, start_ns: int, end_ns: int, map_frame: str
) -> list[PedestrianFrame]:
    """Read per-frame GRS cuboid centers projected onto the onboard map."""
    record = next(
        reader.iter_decoded_messages(
            topics=("/connector/tf_static",), ending_at=start_ns, reverse=True
        ),
        None,
    )
    if record is None:
        raise McapError("GRS connector was unavailable at the start of the window")
    connector = next(
        (
            item
            for item in record.decoded_message.transforms
            if item.header.frame_id == "grs_rslidar"
            and item.child_frame_id == map_frame
        ),
        None,
    )
    if connector is None:
        raise McapError(f"GRS connector has no grs_rslidar -> {map_frame} transform")

    rotation = connector.transform.rotation
    if abs(rotation.x) > 1e-8 or abs(rotation.y) > 1e-8:
        raise McapError("GRS connector has a non-planar rotation")
    yaw = atan2(2 * rotation.w * rotation.z, 1 - 2 * rotation.z**2)
    c, s = cos(yaw), sin(yaw)
    translation = connector.transform.translation

    frames: list[PedestrianFrame] = []
    for _, _, message, update in reader.iter_decoded_messages(
        topics=("/annotations/pedestrians",), starting_at=start_ns, ending_before=end_ns
    ):
        positions: list[tuple[float, float]] = []
        for entity in update.entities:
            if entity.frame_id != connector.header.frame_id:
                raise McapError(
                    f"pedestrian annotation has unexpected frame {entity.frame_id!r}"
                )
            for cuboid in entity.cubes:
                position = cuboid.pose.position
                dx = position.x - translation.x
                dy = position.y - translation.y
                # The connector gives the pose of map in GRS. Apply its inverse.
                positions.append((c * dx + s * dy, -s * dx + c * dy))
        frames.append(PedestrianFrame(message.log_time, positions))

    if not frames:
        raise McapError("no pedestrian annotation updates in the requested window")
    return frames


def print_window(reader: McapReader, start_seconds: int, end_seconds: int) -> None:
    origin_ns = recording_start_time(reader)
    start_ns = origin_ns + start_seconds * 1_000_000_000
    end_ns = origin_ns + end_seconds * 1_000_000_000
    log_times: dict[str, list[int]] = {topic: [] for topic in ONBOARD_TOPICS}
    lidar_stamps: set[int] = set()
    nonzero_commands = 0

    for _, channel, message, decoded in iter_onboard_window(reader, start_ns, end_ns):
        topic = channel.topic
        log_times[topic].append(message.log_time)
        if topic == LIDAR_TOPIC:
            stamp = decoded.header.stamp
            lidar_stamps.add(stamp.sec * 1_000_000_000 + stamp.nanosec)
        elif topic == CMD_VEL_TOPIC and (
            decoded.linear.x != 0 or decoded.angular.z != 0
        ):
            nonzero_commands += 1

    print(f"Window: [{start_seconds}, {end_seconds}) s from the first MCAP log_time")
    print(f"First MCAP log_time (ns): {origin_ns}")
    for topic, times in log_times.items():
        print(f"{topic}: {len(times):,} messages")
        if times:
            first = (times[0] - origin_ns) / 1e9
            last = (times[-1] - origin_ns) / 1e9
            print(f"  log_time range (s from scene start): {first:.9f} to {last:.9f}")

    lidar_count = len(log_times[LIDAR_TOPIC])
    print(
        f"LiDAR: {len(lidar_stamps):,} distinct header stamps, "
        f"{lidar_count - len(lidar_stamps):,} additional records sharing a stamp"
    )
    print(f"Commands with nonzero linear.x or angular.z: {nonzero_commands:,}")


def print_summary(summary: Summary) -> None:
    statistics = summary.statistics
    message_counts = statistics.channel_message_counts if statistics else {}
    compression = sorted(
        {chunk.compression or "none" for chunk in summary.chunk_indexes}
    )

    print(f"Channels: {len(summary.channels)}")
    print(f"Schemas: {len(summary.schemas)}")
    print(f"Chunk compression: {', '.join(compression) or 'unavailable'}")
    if statistics is None:
        print("Message statistics: unavailable")
    else:
        print(f"Messages: {statistics.message_count:,}")
        if statistics.message_count:
            start = statistics.message_start_time
            end = statistics.message_end_time
            print(f"Log time range (ns): {start} to {end}")
            print(f"Duration: {(end - start) / 1_000_000_000:.3f} s")

    print()
    print("MESSAGES  MESSAGE ENCODING  SCHEMA ENCODING  TOPIC  SCHEMA")
    for channel in sorted(summary.channels.values(), key=lambda channel: channel.topic):
        schema = summary.schemas.get(channel.schema_id)
        schema_encoding = schema.encoding if schema else "-"
        schema_name = schema.name if schema else "-"
        count = message_counts.get(channel.id)
        count_text = str(count) if count is not None else "-"
        print(
            f"{count_text:>8}  {channel.message_encoding:16}  {schema_encoding:15}  "
            f"{channel.topic}  {schema_name}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="path to a local MCAP recording")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--timing",
        action="store_true",
        help="decode and compare Jackal stream timestamps",
    )
    mode.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="decode a half-open onboard window in whole seconds from the first log_time",
    )
    args = parser.parse_args()
    if args.window and not 0 <= args.window[0] < args.window[1]:
        parser.error("--window requires 0 <= START < END")

    path = args.path
    try:
        with path.open("rb") as recording:
            if args.window:
                print(f"MCAP: {path}")
                reader = make_reader(recording, decoder_factories=[DecoderFactory()])
                print_window(reader, *args.window)
                return
            if args.timing:
                timing = read_timing(
                    make_reader(recording, decoder_factories=[DecoderFactory()])
                )
            else:
                summary = make_reader(recording).get_summary()
    except (
        McapError,
        OSError,
        StopIteration,
        StructError,
        UnicodeDecodeError,
    ) as error:
        detail = str(error) or "unexpected end of file"
        operation = "scan MCAP timing" if args.timing else "read MCAP summary"
        if args.window:
            operation = "read onboard MCAP window"
        parser.exit(1, f"{parser.prog}: could not {operation} from {path}: {detail}\n")

    if args.timing:
        print(f"MCAP: {path}")
        print_timing(timing)
    else:
        if summary is None:
            parser.exit(1, f"{parser.prog}: {path} has no MCAP summary\n")

        print(f"MCAP: {path}")
        print_summary(summary)


if __name__ == "__main__":
    main()
