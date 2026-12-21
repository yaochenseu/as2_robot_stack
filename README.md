# As2 Robot Stack — public code snapshot

Temporary public snapshot (2026-12-21) of our Unitree As2 + PiPER X robot code, shared for code review / solution design.

## Contents

- `as2_mind/` — embodied agent stack on the robot:
  - `as2_mind/` — System 2 (deepseek-flash tool loop) + System 1 RUA visual-action loop, VENOM memory (SQLite EPM), ECM tools, perception helpers, voice/text IO.
  - `sim/` — MuJoCo simulator (`sim_daemon.py`), scenes (`scenes/`), real-map assets (`slam_maps/`), map/scene builders.
  - `config/` — `mind_config.yaml`, `calibration.json` (no secrets).
  - `scripts/`, `tests/`, `docs/`, `pyproject.toml`.
- `follow_ant/` — companion/leash follow service (`as2_follow_host`), person vision node, reactive/leash controllers, local planner (`mv_follow`), MuJoCo eval harness, tests.
- `as2_nav/` — navigation ops scripts, docs, host tools, data.
- `src/` — ROS 2 packages used by the stack: `as2_nav_tools`, `as2_hmi`, `as2_bringup`, `basic`, `cloud_sor`, `lidar_localization_ros2`, `ndt_omp_ros2`, `PCT-SCAN-ROS2`, `super_lio`, `livox_ros_driver2`.
- `third_party_versions.txt`

Useful docs:

- `as2_mind/docs/CODEBASE_STATUS.md` — current codebase & runtime status.
- `as2_mind/docs/TOUR_MEMORY_REQUIREMENTS.md` — tour-memory requirement brief.
- `as2_mind/docs/USER_COMMANDS_AND_USAGE.md` — commands and manual usage.
- `as2_mind/docs/HARDWARE_SYNC_CHECKLIST.md` — real-dog sync notes.
- `as2_mind/docs/map_fidelity/` — map-vs-point-cloud comparison images.

## Not included in this snapshot

- Credentials: `as2_mind/config/secrets.env` (API keys) and any tokens/keys — excluded.
- Dev environment / caches: `as2_mind/.venv/`, `__pycache__`, `.pytest_cache`.
- Runtime data: `as2_mind/data/` (model weights, SQLite memory, evidence videos/images, traces, eval outputs), `follow_ant/results/` (videos), `as2_mind/docs/hardware_photos/`.
- **DualMap** — third-party project (Apache-2.0, github.com/Eku127/DualMap), cloned separately and not part of this repository.
- The full private backup (with `.venv` and runtime data) remains in the private repository `unitree_dog`.

## Notes

- Shared as-is for review/discussion; code is our own except vendored third-party components under `src/` and `follow_ant/` (each retains its own license).
- Sim scenes reference meshes under `sim/assets/` and model weights / data normally kept outside this snapshot; the full runnable environment lives on the robot workstation.
