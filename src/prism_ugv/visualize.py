"""View a window of onboard NavWareSet data in Rerun."""

import argparse
from dataclasses import dataclass
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from sys import stderr
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from mcap.exceptions import McapError
from mcap.reader import McapReader, make_reader
from mcap_ros2.decoder import DecoderFactory
from numpy.typing import NDArray

from prism_ugv.navwareset import (
    CAMERA_TOPIC,
    CMD_VEL_TOPIC,
    LIDAR_TOPIC,
    MAP_TOPIC,
    PedestrianFrame,
    TimedPosition,
    iter_onboard_window,
    read_map_at,
    read_map_positions,
    read_pedestrian_positions,
    recording_start_time,
)
from prism_ugv.prepare import OUTPUT_DIR
from prism_ugv.splits import SCENE_SPLITS

PREVIEW_WINDOW = (114, 119)

LINEAR_X = f"{CMD_VEL_TOPIC}/linear_x"
ANGULAR_Z = f"{CMD_VEL_TOPIC}/angular_z"
TF_PATH = f"{MAP_TOPIC}/tf_trajectory"
AMCL_PATH = f"{MAP_TOPIC}/amcl"
PEDESTRIANS_PATH = "/reference/grs/pedestrians"


def camera_image(message: Any) -> rr.Image | rr.EncodedImage:
    encoding = getattr(message, "encoding", None)
    if encoding is None:
        return rr.EncodedImage(contents=bytes(message.data), media_type="image/jpeg")
    if encoding != "rgb8":
        raise ValueError(f"unsupported raw camera encoding {encoding!r}")

    data = bytes(message.data)
    if message.step < message.width * 3 or len(data) != message.height * message.step:
        raise ValueError(
            "RGB image payload does not match the recorded dimensions and stride"
        )
    pixels = np.ndarray(
        (message.height, message.width, 3),
        dtype=np.uint8,
        buffer=data,
        strides=(message.step, 3, 1),
    )
    return rr.Image(pixels, color_model="RGB")


def point_positions(cloud: Any) -> NDArray[np.float32]:
    """Read the recorded float32 XYZ fields using the PointCloud2 strides."""
    axes = ("x", "y", "z")
    fields = {field.name: field for field in cloud.fields}
    if any(
        axis not in fields or fields[axis].datatype != 7 or fields[axis].count != 1
        for axis in axes
    ):
        raise ValueError("PointCloud2 requires scalar FLOAT32 x, y and z fields")

    float_format = ">f4" if cloud.is_bigendian else "<f4"
    layout = np.dtype(
        {
            "names": axes,
            "formats": (float_format,) * len(axes),
            "offsets": [fields[axis].offset for axis in axes],
            "itemsize": cloud.point_step,
        }
    )
    data = bytes(cloud.data)
    if (
        cloud.row_step < cloud.width * cloud.point_step
        or len(data) != cloud.height * cloud.row_step
    ):
        raise ValueError(
            "PointCloud2 payload does not match the recorded dimensions and strides"
        )

    points = np.ndarray(
        shape=(cloud.height, cloud.width),
        dtype=layout,
        buffer=data,
        strides=(cloud.row_step, cloud.point_step),
    )
    return np.stack([points[axis] for axis in axes], axis=-1).reshape(-1, 3)


@dataclass
class MapWindow:
    grid: Any
    tf_positions: list[TimedPosition]
    amcl_positions: list[TimedPosition]
    pedestrians: list[PedestrianFrame] | None = None

    def view(self) -> rrb.Spatial3DView:
        positions = [pose.xy for pose in self.tf_positions + self.amcl_positions]
        if self.pedestrians is not None:
            positions.extend(
                xy for frame in self.pedestrians for xy in frame.positions_xy
            )
        x, y = zip(*positions)
        center_x = (min(x) + max(x)) / 2
        center_y = (min(y) + max(y)) / 2
        z = self.grid.info.origin.position.z
        height = max(3.0, 1.8 * max(max(x) - min(x), max(y) - min(y)))
        history = rrb.VisibleTimeRange(
            "log_time",
            start=rrb.TimeRangeBoundary.infinite(),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        )
        contents = ["+ $origin/**"]
        name = "Onboard map · TF path and AMCL points"
        if self.pedestrians is not None:
            contents.append(f"+ {PEDESTRIANS_PATH}")
            name = "Onboard map · GRS pedestrians in purple"
        return rrb.Spatial3DView(
            name=name,
            origin=MAP_TOPIC,
            contents=contents,
            overrides={TF_PATH: history, AMCL_PATH: history},
            spatial_information=rrb.SpatialInformation(
                target_frame=self.grid.header.frame_id
            ),
            eye_controls=rrb.EyeControls3D(
                kind="Orbital",
                position=[center_x, center_y, z + height],
                look_target=[center_x, center_y, z],
                eye_up=[0.0, 1.0, 0.0],
            ),
            line_grid=rrb.LineGrid3D(visible=False),
        )

    def log(self, recording: rr.RecordingStream) -> None:
        info = self.grid.info
        position, rotation = info.origin.position, info.origin.orientation
        frame = rr.CoordinateFrame(self.grid.header.frame_id)
        cells = np.asarray(self.grid.data, dtype=np.int8).reshape(
            (info.height, info.width)
        )
        # ROS stores the bottom row first; Rerun's image buffer starts at the top.
        image = np.flipud(cells).astype(np.uint8, copy=False)
        recording.log(
            MAP_TOPIC,
            frame,
            rr.GridMap(
                data=image.tobytes(),
                format=rr.components.ImageFormat(
                    width=info.width,
                    height=info.height,
                    color_model="L",
                    channel_datatype="U8",
                ),
                cell_size=info.resolution,
                translation=[position.x, position.y, position.z],
                quaternion=rr.Quaternion(
                    xyzw=[rotation.x, rotation.y, rotation.z, rotation.w]
                ),
                colormap="RvizMap",
                draw_order=0.0,
            ),
            static=True,
            strict=True,
        )

        recording.log(TF_PATH, frame, static=True)
        recording.log(AMCL_PATH, frame, static=True)
        for previous, pose in pairwise(self.tf_positions):
            recording.set_time("log_time", timestamp=np.datetime64(pose.log_time, "ns"))
            recording.log(
                TF_PATH,
                rr.LineStrips3D(
                    [
                        [
                            (*previous.xy, position.z + 0.02),
                            (*pose.xy, position.z + 0.02),
                        ]
                    ],
                    radii=0.035,
                    colors=[0, 98, 184],
                ),
                strict=True,
            )
        for pose in self.amcl_positions:
            recording.set_time("log_time", timestamp=np.datetime64(pose.log_time, "ns"))
            recording.log(
                AMCL_PATH,
                rr.Points3D(
                    [(*pose.xy, position.z + 0.06)],
                    radii=0.055,
                    colors=[232, 115, 24],
                ),
                strict=True,
            )

        if self.pedestrians is not None:
            recording.log(PEDESTRIANS_PATH, frame, static=True)
            for sample in self.pedestrians:
                recording.set_time(
                    "log_time", timestamp=np.datetime64(sample.log_time, "ns")
                )
                recording.log(
                    PEDESTRIANS_PATH,
                    rr.Points3D(
                        [(*xy, position.z + 0.1) for xy in sample.positions_xy],
                        radii=0.105,
                        colors=[143, 50, 165],
                    ),
                    strict=True,
                )


def blueprint(map_window: MapWindow | None = None) -> rrb.Blueprint:
    commands = rrb.TimeSeriesView(name="Jackal velocity commands", origin=CMD_VEL_TOPIC)
    bottom = rrb.Horizontal(map_window.view(), commands) if map_window else commands
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name="Jackal camera", origin=CAMERA_TOPIC),
                rrb.Spatial3DView(name="Jackal LiDAR", origin=LIDAR_TOPIC),
            ),
            bottom,
            row_shares=[1, 1] if map_window else [3, 2],
        ),
        rrb.TimePanel(state="expanded", timeline="log_time"),
        collapse_panels=True,
    )


def log_window(
    recording: rr.RecordingStream, reader: McapReader, start_ns: int, end_ns: int
) -> None:
    recording.set_log_time_enabled(False)
    recording.log(LIDAR_TOPIC, rr.ViewCoordinates.FLU, static=True)
    recording.log(LINEAR_X, rr.SeriesLines(names="linear.x (m/s)"), static=True)
    recording.log(ANGULAR_Z, rr.SeriesLines(names="angular.z (rad/s)"), static=True)

    for _, channel, message, decoded in iter_onboard_window(reader, start_ns, end_ns):
        topic = channel.topic
        recording.set_time("log_time", timestamp=np.datetime64(message.log_time, "ns"))

        if topic == CAMERA_TOPIC:
            recording.log(topic, camera_image(decoded), strict=True)
        elif topic == LIDAR_TOPIC:
            recording.log(topic, rr.Points3D(point_positions(decoded)), strict=True)
        elif topic == CMD_VEL_TOPIC:
            recording.log(LINEAR_X, rr.Scalars(decoded.linear.x), strict=True)
            recording.log(ANGULAR_Z, rr.Scalars(decoded.angular.z), strict=True)


def visualize(
    path: Path,
    start: int,
    end: int,
    *,
    save: Path | None = None,
    show_map: bool = False,
    pedestrians: bool = False,
    name: str | None = None,
) -> None:
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        origin_ns = recording_start_time(reader)
        start_ns = origin_ns + start * 1_000_000_000
        end_ns = origin_ns + end * 1_000_000_000
        map_window = None
        if show_map or pedestrians:
            grid = read_map_at(reader, start_ns)
            tf_positions, amcl_positions = read_map_positions(
                reader, start_ns, end_ns, grid.header.frame_id
            )
            map_window = MapWindow(grid, tf_positions, amcl_positions)
            if pedestrians:
                try:
                    protobuf_decoder = import_module(
                        "mcap_protobuf.decoder"
                    ).DecoderFactory
                except ModuleNotFoundError as error:
                    raise McapError(
                        "--pedestrians requires mcap-protobuf-support; "
                        "run with uv run --with mcap-protobuf-support==0.6.0"
                    ) from error
                with path.open("rb") as reference_stream:
                    reference_reader = make_reader(
                        reference_stream,
                        decoder_factories=[DecoderFactory(), protobuf_decoder()],
                    )
                    map_window.pedestrians = read_pedestrian_positions(
                        reference_reader, start_ns, end_ns, grid.header.frame_id
                    )

        application_id = "PRISM-UGV Map" if map_window else "PRISM-UGV"
        if pedestrians:
            application_id += " - GRS"
        with rr.RecordingStream(application_id) as recording:
            layout = blueprint(map_window)
            if save:
                recording.save(save, default_blueprint=layout)
            else:
                recording.spawn(default_blueprint=layout)
            if name is not None:
                recording.send_recording_name(name)
            log_window(recording, reader, start_ns, end_ns)
            if map_window:
                map_window.log(recording)
            recording.flush()
            recording.disconnect()


def save_previews() -> int:
    directory = OUTPUT_DIR / "previews"
    directory.mkdir(parents=True, exist_ok=True)
    start, end = PREVIEW_WINDOW
    failures = 0
    for scene in sorted(
        scene for members in SCENE_SPLITS.values() for scene in members
    ):
        output = directory / f"jackal-{scene}-{start}-{end}.rrd"
        if output.is_file():
            print(f"{output}: already exists, skipping", flush=True)
            continue
        try:
            with TemporaryDirectory(prefix=f".scene-{scene}-", dir=directory) as temp:
                staged = Path(temp) / output.name
                visualize(
                    OUTPUT_DIR / f"{scene}.mcap",
                    start,
                    end,
                    save=staged,
                    show_map=True,
                    name=f"Jackal scene {scene}",
                )
                output.hardlink_to(staged)
        except (McapError, OSError, ValueError) as error:
            print(f"{output}: {error}", file=stderr, flush=True)
            failures += 1
        else:
            print(f"Saved {output}", flush=True)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", help="path to a local MCAP recording"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="save [114, 119) s RRD previews for all Jackal scenes",
    )
    parser.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="half-open window in whole seconds from the first MCAP log_time",
    )
    parser.add_argument(
        "--save", type=Path, metavar="RRD", help="save a recording for later viewing"
    )
    parser.add_argument(
        "--map",
        action="store_true",
        help="show the onboard map, TF trajectory and AMCL",
    )
    parser.add_argument(
        "--pedestrians",
        action="store_true",
        help="enable the reference GRS pedestrian layer on the map",
    )
    args = parser.parse_args()
    if args.all:
        if any((args.path, args.window, args.save, args.map, args.pedestrians)):
            parser.error(
                "--all uses a fixed window and cannot be combined with single-scene arguments"
            )
        try:
            failures = save_previews()
        except OSError as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
        if failures:
            parser.exit(1, f"{parser.prog}: {failures} preview(s) failed\n")
        return
    if args.path is None or args.window is None:
        parser.error("a path and --window are required for a single scene")
    start, end = args.window
    if not 0 <= start < end:
        parser.error("--window requires 0 <= START < END")

    try:
        visualize(
            args.path,
            start,
            end,
            save=args.save,
            show_map=args.map,
            pedestrians=args.pedestrians,
        )
    except (McapError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
