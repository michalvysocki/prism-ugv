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

The manifest covers 21 Jackal scenes. Seven are distributed as ready-to-use MCAP files by Voxel51, and 14 come from onboard ROS 1 bags distributed by dat@UBFC. The download is about 113 GB, and the converted files add about 80 GB. Leave extra space for the temporary uncompressed bag during conversion.

| Directory | Contents |
| --- | --- |
| `data/raw/navwareset/` | MCAP files from the pinned Voxel51 revision |
| `data/raw/navwareset/source/` | Original ZIP archives from dat@UBFC |
| `data/derived/navwareset/` | Converted MCAP files, CSV exports, and Rerun recordings |

The downloader verifies size and SHA-256 and reuses matching local files. Preparation skips existing MCAPs in batch mode. To convert a single archive, use `--scene 20` in place of `--all`. All recordings and exports stay under the Git-ignored `data/` directory.

## Inspect, visualize, and export

The example uses a five-second window from an original onboard recording. Windows are half-open and relative to the first MCAP `log_time`.

```sh
uv run --locked python -m prism_ugv.navwareset data/derived/navwareset/20.mcap --timing
uv run --locked python -m prism_ugv.visualize data/derived/navwareset/20.mcap --window 114 119 --map
uv run --locked python -m prism_ugv.export data/derived/navwareset/20.mcap --output data/derived/navwareset/20-odometry-cmd.csv
```

The conversion preserves raw RGB and LiDAR layouts, TF and ROS header timestamps. It copies the bag record time to MCAP `log_time` and `publish_time` because the source has no separate publish timestamp. The CSV pairs each odometry sample with the latest `cmd_vel` recorded at or before that sample. Commands older than 300 ms are marked stale. External tracking and pedestrian annotations are excluded from the odometry export.

## Scene splits

`prism_ugv.splits.SCENE_SPLITS` defines the Milestone 0 split. Assign every window and every representation of a scene to the same split.

| Split | Scenes |
| --- | --- |
| Train | 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26 |
| Validation | 41, 42, 45, 47, 51 |
| Test | 43, 44, 46, 49, 52 |

Training uses NavWareSet's Group 1 and both evaluation splits use Group 2. Social and non-social recordings of the same scenario within a participant group stay together. Validation and test scenes have overlapping participants, and all three splits share the recording environment. See the [official scene table](https://anr-navware.github.io/navwareset/).

## Development checks

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
```

## Dataset sources

- [NavWareSet project and scene table](https://anr-navware.github.io/navwareset/)
- [Original NavWareSet dataset at dat@UBFC](https://doi.org/10.25666/DATAUBFC-2025-05-22)
- [Voxel51 NavWareSet conversion](https://huggingface.co/datasets/Voxel51/navwareset)
