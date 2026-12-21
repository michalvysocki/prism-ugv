"""NavWareSet Jackal scene IDs for the Milestone 0 data split."""

SCENE_SPLITS: dict[str, tuple[int, ...]] = {
    "train": (15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26),
    "validation": (41, 42, 45, 47, 51),
    "test": (43, 44, 46, 49, 52),
}
