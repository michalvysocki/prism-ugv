# PRISM-UGV

PRISM-UGV is an experimental ground robotics project for world model-based autonomy. Milestone 0 provides a local data pipeline for Clearpath Jackal recordings from NavWareSet. It downloads and verifies recordings, converts ROS 1 bags to MCAP, inspects timing, exports odometry and commands, and visualizes sensor data in Rerun.

## Setup

Install [uv](https://docs.astral.sh/uv/) and `curl`, then run these commands from the repository root on macOS or Linux.

```sh
uv python install 3.12
uv sync --locked
```

## Download and prepare the data

```sh
uv run --locked python -m prism_ugv.download
uv run --locked --with rosbags==0.11.11 python -m prism_ugv.prepare --all
```

The default workflow uses original onboard ROS 1 bags from dat@UBFC for all 21 Jackal scenes. The ZIP archives use about 123 GB. Leave additional space for the converted MCAP files and the temporary uncompressed bag.

| Directory | Contents |
| --- | --- |
| `data/raw/navwareset/source/` | Original ZIP archives from dat@UBFC |
| `data/derived/navwareset/` | Converted onboard MCAP files, CSV exports, and Rerun recordings |
| `data/raw/navwareset/` | Optional MCAP files from the pinned Voxel51 revision |

The downloader verifies size and SHA-256 and reuses matching local files. Preparation skips existing MCAPs in batch mode. To convert a single archive, use `--scene 20` in place of `--all`. All recordings and exports stay under the Git-ignored `data/` directory.

### Optional Voxel51 reference recordings

Seven scenes also have Voxel51 versions with external tracking and annotations for visual inspection. Download those versions separately when needed.

```sh
uv run --locked python -m prism_ugv.download --voxel51
```

Use the MCAP files under `data/derived/navwareset/` for the common onboard pipeline. Each Voxel51 recording shares the same scene ID and split with its original counterpart.

## Inspect, visualize, and export

The Rerun command displays the five-second window `[114, 119)` s, measured from the first MCAP `log_time`. The `--timing` inspection and the CSV export in this example cover the entire scene.

```sh
uv run --locked python -m prism_ugv.navwareset data/derived/navwareset/20.mcap --timing
uv run --locked python -m prism_ugv.visualize data/derived/navwareset/20.mcap --window 114 119 --map
uv run --locked python -m prism_ugv.export data/derived/navwareset/20.mcap --output data/derived/navwareset/20-odometry-cmd.csv
```

The conversion preserves raw RGB and LiDAR layouts, TF and ROS header timestamps. It copies the bag record time to MCAP `log_time` and `publish_time` because the source has no separate publish timestamp. The CSV pairs each odometry sample with the latest `cmd_vel` recorded at or before that sample. Commands older than 300 ms are marked stale. External tracking and pedestrian annotations are excluded from the odometry export.

### Export odometry for all Jackal scenes

```sh
uv run --locked python -m prism_ugv.export --all
```

This writes one CSV per scene to `data/derived/navwareset/odometry/` and prints a quality report with pose jumps, timing gaps, and missing or stale commands. Each run replaces the CSV files in that directory. If a scene fails, its old CSV is renamed to `<scene>.csv.stale` so that training cannot use it.

### Browse all Jackal scenes in Rerun

Generate a five-second RRD preview for each of the 21 converted scenes, then open them together.

```sh
uv run --locked python -m prism_ugv.visualize --all
uv run --locked rerun data/derived/navwareset/previews/*.rrd
```

The batch uses `[114, 119)` s from the first MCAP `log_time` of each scene and skips existing previews. Each preview includes the camera, LiDAR, velocity commands, onboard map, TF trajectory, and AMCL. Choose the active recording by scene number in Rerun's **Sources** panel.

## Scene splits

`prism_ugv.splits.SCENE_SPLITS` defines the Milestone 0 split. Assign every window and every representation of a scene to the same split.

| Split | Scenes |
| --- | --- |
| Train | 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26 |
| Validation | 41, 42, 45, 47, 51 |
| Test | 43, 44, 46, 49, 52 |

Training uses NavWareSet's Group 1 and both evaluation splits use Group 2. Social and non-social recordings of the same scenario within a participant group stay together. Validation and test scenes have overlapping participants, and all three splits share the recording environment. See the [official scene table](https://anr-navware.github.io/navwareset/).

## Motion model

The motion model predicts where the Jackal will be over the next 2 s, given its last 0.5 s of motion and the commands it will receive. Delayed kinematics models command delay, inertia, and turn scale. A small GRU then corrects its velocities.

```sh
uv run --locked python -m prism_ugv.export --all
uv run --locked python -m prism_ugv.train
uv run --locked python -m prism_ugv.evaluate --networks
```

Training fits the kinematic parameters, trains three networks with different seeds, and saves them to `data/derived/navwareset/models/`. It refuses to replace saved networks unless you pass `--overwrite`. Evaluation uses the validation scenes. Add `--test` only for the final result of a chosen model.

Errors on the test scenes, 2 s ahead, for windows where the robot moves:

| Model | Mean position | Mean yaw | 95th percentile position |
| --- | --- | --- | --- |
| Ideal kinematics | 12.9 cm | 8.7° | 28.6 cm |
| Delayed kinematics | 5.7 cm | 3.8° | 13.8 cm |
| Residual GRU (seed 2) | 2.1 cm | 1.2° | 5.2 cm |

All recordings come from one robot and one building. Accuracy on other floors, or on commands unlike the recorded ones, is untested.

## Development checks

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
uv run --locked pytest
```

## Dataset sources

- [NavWareSet project and scene table](https://anr-navware.github.io/navwareset/)
- [Original NavWareSet dataset at dat@UBFC](https://doi.org/10.25666/DATAUBFC-2025-05-22)
- [Voxel51 NavWareSet conversion](https://huggingface.co/datasets/Voxel51/navwareset)
