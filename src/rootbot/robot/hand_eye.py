# Тут буде hand-eye калібрування (камера на руці, ADR 0005):
# - завантаження config/calibration/hand_eye.yaml (камера -> фланець, площина дошки);
# - camera_pose_in_base(flange_pose) -> поза камери в системі бази робота на момент кадру;
# - розв'язок cv2.calibrateHandEye за парами (поза фланця, поза шахівниці в камері)
#   для scripts/calibrate_hand_eye.py.
# Див. docs/calibration.md, крок 2.
