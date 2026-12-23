# AGENTS.md — PRISM-UGV

PRISM-UGV is an experimental ground robotics project for world model-based autonomy. M0 established the NavWareSet data pipeline. M1 delivered a validated Jackal motion model: delayed kinematics corrected by a small GRU. M2 focuses on closed-loop simulation and classical autonomy.

## Collaboration

- Before each implementation step, explain its purpose and proposed approach. Keep changes small, reviewable, and within the agreed scope. Introduce dependencies only when the current step needs them and their use is agreed.
- Reply in the user's language. Keep the README and project notes in English.
- Commit, push, or switch branches only with explicit permission for that action.
- Change `AGENTS.md`, `CLAUDE.md`, or the Obsidian notes only when asked.

## Repository layout

- `src/prism_ugv/download.py` defines the source manifest and verifies archives.
- `src/prism_ugv/prepare.py` converts original ROS bags to indexed MCAP files.
- `src/prism_ugv/navwareset.py` reads and inspects recordings, timestamps, and TF.
- `src/prism_ugv/export.py` extracts odometry and pairs it with velocity commands.
- `src/prism_ugv/visualize.py` generates individual and batch Rerun previews.
- `src/prism_ugv/splits.py` assigns whole scenes to training, validation, and test.
- `src/prism_ugv/windows.py` cuts exported odometry into 2.5 s windows.
- `src/prism_ugv/motion.py` and `src/prism_ugv/fit.py` define and fit the kinematic models.
- `src/prism_ugv/network.py` and `src/prism_ugv/train.py` define and train the residual GRU.
- `src/prism_ugv/evaluate.py` compares the models on held-out scenes.

## Data rules

- Use the original onboard recordings from dat@UBFC for all 21 Jackal scenes. Source archives live in `data/raw/navwareset/source/` and converted MCAPs in `data/derived/navwareset/`.
- Use Voxel51 MCAPs, GRS tracking, and pedestrian annotations as optional reference data. Keep privileged reference data out of model inputs intended for deployment.
- Keep recordings, archives, CSV exports, and RRD previews under the Git-ignored `data/` directory.
- Preserve source timestamps, coordinate frames, and scene IDs. Match commands using `log_time` at or before the odometry sample. Respect the 300 ms command age limit and represent gaps explicitly.
- Assign all windows and versions of a scene to the same split in `SCENE_SPLITS`.
- Decide on validation scenes. Use `evaluate --test` only for the final result of a chosen model.
- Keep dataset ingestion, visualization, model training, planning, and deployment separate. Start with a simple baseline and record the configuration and evaluation split for each experiment.

## Checks

Use Python 3.12 and `uv`. Run these checks from the repository root for Python changes, then exercise the affected CLI or data path on a small representative input.

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
uv run --locked pytest
```
