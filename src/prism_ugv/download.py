"""Download original NavWareSet Jackal archives or Voxel51 reference recordings."""

import argparse
import fcntl
import os
import subprocess
from hashlib import file_digest
from pathlib import Path
from typing import NamedTuple

REVISION = "b878cbb202429a13c8e54525e9d6ff66605182bf"
BASE_URL = f"https://huggingface.co/datasets/Voxel51/navwareset/resolve/{REVISION}/data"
UBFC_URL = "https://search-data.ubfc.fr/dl_data.php?file="
RAW_DIR = Path("data/raw/navwareset")


class Scene(NamedTuple):
    path: str
    size: int | None
    sha256: str | None
    url: str | None = None


VOXEL51_SCENES = (
    # Hugging Face Git LFS pointers from the pinned revision.
    Scene(
        "15.mcap",
        4346955839,
        "2a5892a9dba92d24874c262bb566154241844a2af2074a8c9801ee51e41a5344",
    ),
    Scene(
        "16.mcap",
        4390794635,
        "8256e9186780ac303ba1e60eb7b26f517702f5f1e89c4a4a1883a893d6737a68",
    ),
    Scene(
        "17.mcap",
        4107320416,
        "9c7a41d380a368eaf384bb78360b2a7db16744241ef6bde83d435d11dbb0544f",
    ),
    Scene(
        "18.mcap",
        4298970516,
        "966af4fff19c82f7858a2271e54191453f89146c77d1ff57f86b8787d0204f96",
    ),
    Scene(
        "25.mcap",
        4278027437,
        "25da4f39a658b11526861ececebe0a5366a45ed12909b2b00e3370d7e39da51d",
    ),
    Scene(
        "46.mcap",
        4178290093,
        "a1d22128b5191a3ceecc5740b349a4de7159afb694d59f29f97c73b83254c55f",
    ),
    Scene(
        "47.mcap",
        4234526134,
        "4e36d17ebe4cdc7b2830d0832034b03b64f4feea5151431c42bd1e9488b6afa2",
    ),
)

# Official dat@UBFC archives. SHA-256 from CRC-checked local downloads.
SCENES = (
    Scene(
        "source/15_robot.zip",
        5407106851,
        "af5d6d784caa4af0a1a5e08445ed2130b16c5c6c161e046aa3be61db88bb7865",
        f"{UBFC_URL}315",
    ),
    Scene(
        "source/16_robot.zip",
        5526278639,
        "9f1ea6f655c947b46ab9754ce50184a0c84a89949b79cdb423e3320e573b940c",
        f"{UBFC_URL}317",
    ),
    Scene(
        "source/17_robot.zip",
        5482029353,
        "228393b8d48ba5883800c8e9eead7e658e9a621f48b9226b21b19e164ad1e236",
        f"{UBFC_URL}318",
    ),
    Scene(
        "source/18_robot.zip",
        5792407026,
        "c5415e5e78113ff1c4a036c696c7ef10ebe86bc3f2fc494aec7ec5d002738c2d",
        f"{UBFC_URL}319",
    ),
    Scene(
        "source/19_robot.zip",
        5359576229,
        "d375330ef5bcf74aa40a00edbec1a20c999b5aaeb4ecdb1da5dcd1a4b3cabf3d",
        f"{UBFC_URL}320",
    ),
    Scene(
        "source/20_robot.zip",
        5783795356,
        "5148257ff8a4a68779a0a697eaee81f05c3d27769e13d5bc2c764365d57796ea",
        f"{UBFC_URL}322",
    ),
    Scene(
        "source/21_robot.zip",
        5465058067,
        "626b132ff232dc9ca559e92b65adf8e8e36bfcd1c36a15df833f73759ac399ff",
        f"{UBFC_URL}323",
    ),
    Scene(
        "source/22_robot.zip",
        5637344941,
        "4b69119ed649cd68f9d626c5a3a5004bd5968a375a35f75259259695ede44f30",
        f"{UBFC_URL}324",
    ),
    Scene(
        "source/23_robot.zip",
        5412317243,
        "408e06564dc5dfee02259e66a06550737144acbb71242211bac9bfa1a76bcae0",
        f"{UBFC_URL}325",
    ),
    Scene(
        "source/25_robot.zip",
        5329601916,
        "4dbc68c4c9a6c8aabb394e1df5de11d74b29376ab7fbed259f97a6bdc17a702e",
        f"{UBFC_URL}326",
    ),
    Scene(
        "source/26_robot.zip",
        5829740527,
        "c7befaab39b45b525ba1fd3596f69b433e2a2250e61e90927f444ee959b6e801",
        f"{UBFC_URL}327",
    ),
    Scene(
        "source/41_robot.zip",
        6287209539,
        "ce7cf6b1b704dae05589957eedb4d65c5fea5288726585d3592d134d7bf0a960",
        f"{UBFC_URL}338",
    ),
    Scene(
        "source/42_robot.zip",
        6334584101,
        "e50c324a6adcf037819b9136ca39e2c7bd7e5d16497632cbea41af3cc6e3cf69",
        f"{UBFC_URL}340",
    ),
    Scene(
        "source/43_robot.zip",
        6300685958,
        "cc1df89a2f2a6fa966b9f60458662b8bd1f04d7fd474b295a5df210a269982ba",
        f"{UBFC_URL}341",
    ),
    Scene(
        "source/44_robot.zip",
        6491273199,
        "b95fa2f6a68baccf50ee1cd598c37773b92a6f2cad14e29c6db140fc5ecf1775",
        f"{UBFC_URL}342",
    ),
    Scene(
        "source/45_robot.zip",
        5872644554,
        "2fc6878c7836c639abb03b0afed914e155e14516ce1e4b83ea8d80ddf92551a9",
        f"{UBFC_URL}343",
    ),
    Scene(
        "source/46_robot.zip",
        6157191843,
        "a872f973af2977da802a962b27a24fa74938342ff374d3783bff49be132d56cb",
        f"{UBFC_URL}344",
    ),
    Scene(
        "source/47_robot.zip",
        6361951225,
        "bf7db95aae5e85acdc64f61b0a309791585a86faf4ca1bb914a64fe2e5dffa5e",
        f"{UBFC_URL}345",
    ),
    Scene(
        "source/49_robot.zip",
        6365679119,
        "0499a46c67760f41c3cb9a856ac3eaa9b76c1c460b41d7643b2ea1430673e0ea",
        f"{UBFC_URL}346",
    ),
    Scene(
        "source/51_robot.zip",
        5766104249,
        "12bbd1acf14b9e99b1d72aecd44a9e750bee0a0bef585d2e292ae04cf08e7dd3",
        f"{UBFC_URL}347",
    ),
    Scene(
        "source/52_robot.zip",
        6203846802,
        "44a582281eab844a31c1948830939dfb33514e8f5601cab9c87971f43e094dc1",
        f"{UBFC_URL}348",
    ),
)


def verify(path: Path, scene: Scene) -> None:
    if scene.size is None or scene.sha256 is None:
        raise ValueError(f"{path}: no expected size and SHA-256 in the manifest")
    size = path.stat().st_size
    if size != scene.size:
        raise ValueError(f"{path}: expected {scene.size:,} bytes, found {size:,}")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != scene.sha256:
        raise ValueError(
            f"{path}: SHA-256 mismatch (expected {scene.sha256}, found {actual})"
        )


def download_scene(scene: Scene, directory: Path) -> None:
    destination = directory / scene.path
    if scene.size is None or scene.sha256 is None:
        print(f"{destination}: skipped (awaiting exact size and SHA-256)", flush=True)
        return
    if destination.exists():
        verify(destination, scene)
        print(f"{destination}: existing size and SHA-256 verified", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(f"{destination.suffix}.part")
    present = partial.stat().st_size if partial.exists() else 0
    if present < scene.size:
        print(f"{destination}: downloading from byte {present:,}", flush=True)
        subprocess.run(
            [
                "curl",
                "--disable",
                "--fail",
                "--location",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "32768",
                "--speed-time",
                "75",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                scene.url or f"{BASE_URL}/{scene.path}",
            ],
            check=True,
        )

    verify(partial, scene)
    # Publish only verified files, preserving any destination created meanwhile.
    destination.hardlink_to(partial)
    partial.unlink()
    print(f"{destination}: downloaded and verified", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voxel51",
        action="store_true",
        help="download the optional Voxel51 reference MCAPs",
    )
    args = parser.parse_args()
    scenes = VOXEL51_SCENES if args.voxel51 else SCENES
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        directory_fd = os.open(RAW_DIR, os.O_RDONLY)
        try:
            # One process at a time may resume or publish files in this directory.
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            for scene in scenes:
                download_scene(scene, RAW_DIR)
        finally:
            os.close(directory_fd)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
