# Scripts of 30.12

Ad-hoc scripts that ran on the real arm and camera during the session. They are **not** part of the
package and are excluded from ruff (`pyproject.toml` → `extend-exclude`). The originals lived in a
temporary folder that was cleared afterwards, so these files are restored from the session transcript:
the code is the version that actually ran (with all later edits applied), only paths were made relative.

Run from the repository root with the conda env `rootbot314`; scripts that use PR #112 code
(`move_warrior.py`, `create_detector`) were run from a worktree of `robot/23-warrior-by-camera`
with `PYTHONPATH=$PWD/src`.

| script | what it does | where it is described |
| --- | --- | --- |
| `nudge_arm.py` | relative joint 7 ±5°, reads real joints first | `01-arm-and-gripper.md` |
| `nudge_gripper_ufactory.py` | UFACTORY gripper attempt (wrong gripper → C19) | `01-arm-and-gripper.md` |
| `nudge_somatic.py` | clear C19, Somatic gripper 0.925 → 0.675 → 0.925 | `01-arm-and-gripper.md` |
| `iden_load.py` | controller payload identification (`iden_tcp_load`) | `02-payload.md` |
| `camera_lag.py` | camera latency: J7 ±10° vs board rotation in frames | `03-hand-eye.md` |
| `freedrive_angles.py` | commanded vs measured joints after freedrive | `03-hand-eye.md` |
| `wiggle_test.py` | flex test: arm holds, human wiggles the gripper | `03-hand-eye.md` |
| `auto_tilt_shots.py` | tilted hand-eye shots around the board (hit C21) | `03-hand-eye.md` |
| `ctl.py` | step-by-step joint control + shot + preview | `03-hand-eye.md` |
| `fast_shots.py` | near-vertical shots: J7 sweep + J5/J6 ±6° | `03-hand-eye.md` |
| `tilt_collect.py` | tilted shots with own DLS IK around the board centre | `03-hand-eye.md` |
| `analysis/*.py` | offline analysis: invariants, scale fit, URDF FK | `03-hand-eye.md`, `05-first-move.md` |
| `step.py`, `mw.sh` | run `move_warrior.py` with Enter before every move | `05-first-move.md` |
| `scan_lib.py` | near-base scan poses + recomputed `sees`/`clearings` | `05-first-move.md` |
