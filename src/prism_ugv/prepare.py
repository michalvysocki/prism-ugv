"""Convert original NavWareSet Jackal recordings from ROS bag to MCAP."""

import argparse
import re
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfileobj
from sys import stderr
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from mcap.exceptions import McapError
from mcap.reader import make_reader
from mcap.writer import Writer

from prism_ugv.download import RAW_DIR, SCENES, Scene, verify

OUTPUT_DIR = Path("data/derived/navwareset")
COMMAND = "uv run --with rosbags==0.11.11 python -m prism_ugv.prepare"


def convert_bag(
    bag_path: Path, mcap_path: Path, scene_id: int, archive_name: str
) -> int:
    rosbag1 = import_module("rosbags.rosbag1")
    serde = import_module("rosbags.serde")
    typesys = import_module("rosbags.typesys")

    # The ROS 2 typestore defines the target CDR layout, including Header without seq.
    typestore = typesys.get_typestore(typesys.Stores.ROS2_HUMBLE)
    try:
        with rosbag1.Reader(bag_path) as bag, mcap_path.open("xb") as stream:
            count = bag.message_count
            start, end = bag.start_time, bag.end_time - 1
            expected_counts = {
                f"/robot{topic}": info.msgcount for topic, info in bag.topics.items()
            }
            writer = Writer(stream, chunk_size=4 * 1024 * 1024)
            writer.start(profile="ros2")
            writer.add_metadata(
                "source",
                {
                    "dataset": "NavWareSet",
                    "scene_id": str(scene_id),
                    "source": "https://doi.org/10.25666/DATAUBFC-2025-05-22",
                    "archive": archive_name,
                    "bag": bag_path.name,
                    "time_policy": "ROS bag record time copied to log_time and publish_time",
                },
            )
            schemas: dict[str, int] = {}
            channels: dict[tuple[str, str], int] = {}
            for connection, timestamp, raw in bag.messages():
                topic = f"/robot{connection.topic}"
                kind = connection.msgtype
                if kind not in schemas:
                    definition, _ = typestore.generate_msgdef(kind, ros_version=2)
                    schemas[kind] = writer.register_schema(
                        kind, "ros2msg", definition.encode()
                    )
                key = (topic, kind)
                if key not in channels:
                    channels[key] = writer.register_channel(topic, "cdr", schemas[kind])

                cdr = bytes(typestore.ros1_to_cdr(raw, kind))
                writer.add_message(
                    channels[key], log_time=timestamp, data=cdr, publish_time=timestamp
                )
            writer.finish()
    except (rosbag1.ReaderError, serde.SerdeError, typesys.TypesysError) as error:
        raise ValueError(f"ROS bag conversion failed: {error}") from error

    with mcap_path.open("rb") as stream:
        summary = make_reader(stream, validate_crcs=True).get_summary()
        if summary is None or summary.statistics is None:
            raise McapError("converted MCAP is missing its index statistics")
        stats = summary.statistics
        counts = {
            channel.topic: stats.channel_message_counts[channel_id]
            for channel_id, channel in summary.channels.items()
        }
        if (
            len(summary.channels) != len(expected_counts)
            or counts != expected_counts
            or (stats.message_count, stats.message_start_time, stats.message_end_time)
            != (count, start, end)
        ):
            raise McapError("converted MCAP index does not match the source bag")
    return count


def verified_archives() -> dict[int, Scene]:
    archives = {}
    for entry in SCENES:
        match = re.fullmatch(r"source/([0-9]+)_robot\.zip", entry.path)
        if match and entry.size is not None and entry.sha256 is not None:
            archives[int(match[1])] = entry
    return archives


def prepare(output: Path, scene_id: int | None = None) -> int:
    archives = verified_archives()
    if not archives:
        raise ValueError("no verified source ZIP archives in the manifest")
    if scene_id is None:
        scene_id = min(archives)
    entry = archives.get(scene_id)
    if entry is None:
        raise ValueError(f"scene {scene_id} has no verified source ZIP in the manifest")
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose another --output")
    if find_spec("rosbags") is None:
        raise ValueError(f"rosbags is required. Run: {COMMAND}")
    archive = RAW_DIR / entry.path
    print(f"Verifying {archive}", flush=True)
    verify(archive, entry)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".prepare-{scene_id}-", dir=output.parent) as temp:
        bag_path = Path(temp) / f"{archive.stem}.bag"
        staged = Path(temp) / f"{scene_id}.mcap"
        print(f"Extracting {bag_path.name}", flush=True)
        with (
            ZipFile(archive) as zipped,
            zipped.open(bag_path.name) as source,
            bag_path.open("xb") as target,
        ):
            copyfileobj(source, target, 8 * 1024 * 1024)

        print("Writing indexed ROS 2 CDR MCAP", flush=True)
        count = convert_bag(bag_path, staged, scene_id, archive.name)
        # Publish only a finished file, preserving any output created meanwhile.
        output.hardlink_to(staged)
    return count


def main() -> None:
    scenes = sorted(verified_archives())
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Run with: {COMMAND}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--scene",
        type=int,
        choices=scenes,
        help="Jackal scene with a verified ZIP (default: lowest available scene ID)",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="convert all verified ZIPs, skipping existing MCAPs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"path for the new MCAP (default: {OUTPUT_DIR}/<scene>.mcap)",
    )
    args = parser.parse_args()
    if args.all and args.output is not None:
        parser.error("--output applies to a single scene")
    if not scenes:
        parser.error("no verified source ZIP archives in the manifest")

    selected = (
        scenes if args.all else [args.scene if args.scene is not None else scenes[0]]
    )
    failures = 0
    for scene_id in selected:
        output = args.output or OUTPUT_DIR / f"{scene_id}.mcap"
        if args.all and output.is_file():
            print(f"{output}: already exists, skipping", flush=True)
            continue
        try:
            count = prepare(output, scene_id)
        except (BadZipFile, KeyError, McapError, OSError, ValueError) as error:
            if not args.all:
                parser.exit(1, f"{parser.prog}: {error}\n")
            print(f"{parser.prog}: scene {scene_id}: {error}", file=stderr, flush=True)
            failures += 1
        else:
            print(f"Wrote {count:,} messages to {output}", flush=True)
    if failures:
        parser.exit(1, f"{parser.prog}: {failures} scene(s) failed\n")


if __name__ == "__main__":
    main()
