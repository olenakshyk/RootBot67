# Фінальні налаштування (на момент успішного переносу)

Копії файлів — в `assets/config/`. Оригінали не в git (`config/local.yaml`, `config/calibration/*.yaml`).

## `config/local.yaml` у worktree PR #112 (`assets/config/local.worktree.yaml`)

| ключ | значення | чому |
| --- | --- | --- |
| `robot.gripper` | `somatic` | на руці Somatic з пінцером |
| `robot.tcp_load` | 1.761 кг, [2.6, −19.4, 96.3] | `iden_tcp_load` |
| `robot.joint_speed_deg_s` / `speed_mm_s` / `debug_speed_mm_s` | 20 / 60 / 60 | Олена: «швидко»; перші спроби 10 / 30 |
| `robot.lift_mm` | 10 | +50 з пози огляду без IK |
| `robot.tool_length_mm` | **400** | URDF 435 → на 3–4 см зависоко |
| `robot.heights_mm.grasp` / `release` | **7 / 16** | 12 зависоко; release 4 → пальці в дошці |
| `robot.floor_z_mm` | 405 | фланець не нижче (кінчики над дошкою) |
| `robot.grasp.close_position.warrior` | **0.08** | 0.15 і 0.10 — замало |
| `robot.gripper_fingers.somatic` | 21 / 37 / 54 мм | кінчики пінцера з URDF |
| `calibration.charuco` | 6×6, DICT_4X4_50, **45.83** / 34.5 мм | переміряно лінійкою |
| `vision.min_confidence` / `sure_confidence` | 0.6 (успіх був при 0.8) | хибні котики-дерева |
| `camera.source` | `pipewire` | USB 2 |

Додатково у worktree (не закомічено): фікс fence, заміри дошки з PR #114 (`48cabd2`, конфлікти розв'язано на
користь #112, лише `board.size_mm: [600, 545]`), `scan_poses.yaml` з `shift_x-80_y+0` першою позою.
Патч усього цього — у зіпі (`worktree-pr112.patch`).

## `config/calibration/camera.yaml` (`assets/config/camera.yaml`)

fx 1356.191, fy 1355.326, cx 952.315, cy 554.228; dist [0.109958, −0.220568, 0.003877, −0.000912, 0];
rms 0.3755 px, 32 кадри, 1920×1080.
Заводські (до калібрування): fx 1378.53, fy 1378.26, cx 962.15, cy 543.24, дисторсія нулі.

## `config/calibration/camera_mount.yaml` (`assets/config/camera_mount.yaml`)

`camera_in_arm`: xyz [−39.257, −94.849, −6.511] мм, rpy [−5.458, −0.168, 0.406]°.

## Контролер xArm (збережено `save_conf`)

TCP load 1.761 кг @ [2.6, −19.4, 96.3]; collision sensitivity 3; TCP offset — нульовий (віртуальні стіни
зупиняють фланець, а не кінчики пальців — код попереджає в лозі).

## Залежності, встановлені в `rootbot314`

`ultralytics 8.4.267`, `torch 2.16.0+cu132` (CUDA на RTX 2050), ваги `models/v9_keep_legacy_boxes_s0.pt` з
GitHub-релізу `weights-v9_keep_legacy_boxes_s0`. Разом з ultralytics прийшов `opencv-python` (поряд з
`opencv-contrib-python`, обидва 5.1.0) — `cv2.aruco.CharucoDetector` на місці.
