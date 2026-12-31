"""Пряма кінематика інструмента з URDF Олени (xarm7_gripper_pincer.urdf, у зіпі, не в git):
де кольорова камера в системі фланця (link7) і де кінчики пальців пінцера залежно від кута.

    python urdf_pincer_fk.py path/to/xarm7_gripper_pincer.urdf

Результат 30.12:
  arm_color_camera у link7: [-36.5, -95.0, -2.0] мм, вісь z [0, 0.08, 0.997] (нахил 4.6°)
  пінцер q -0.42 .. 0.80 рад: зазор між кінчиками -29 .. 54 мм, кінчики 445 .. 405 мм нижче фланця
  (пальці йдуть дугою вниз при закриванні); зазор 16.5 мм (котик) -> 435 мм.
  Кінчик: 21 мм уздовж закривання x 37 мм упоперек.
На практиці (захоплення котика) реальна довжина виявилась ~400 мм, а не 435: див. 05-first-move.md.
"""

import math
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

root = ET.parse(sys.argv[1]).getroot()


def T(xyz, rpy):
    x, y, z = xyz
    a, b, c = rpy
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry @ Rx
    m[:3, 3] = (x, y, z)
    return m


J = {}
for j in root.findall("joint"):
    o = j.find("origin")
    xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
    ax, mm = j.find("axis"), j.find("mimic")
    J[j.find("child").get("link")] = dict(
        name=j.get("name"),
        parent=j.find("parent").get("link"),
        T=T(xyz, rpy),
        axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [0.0, 0.0, 1.0],
        type=j.get("type"),
        mimic=(mm.get("joint"), float(mm.get("multiplier", "1")), float(mm.get("offset", "0")))
        if mm is not None
        else None,
    )
ACT = "pincer_right_control_phalange_joint"


def chain(link, qa):
    m = np.eye(4)
    while link != "link7":
        j = J[link]
        q = 0.0
        if j["type"] != "fixed":
            if j["mimic"]:
                q = j["mimic"][1] * (qa if j["mimic"][0] == ACT else 0) + j["mimic"][2]
            elif j["name"] == ACT:
                q = qa
        R = np.eye(4)
        R[:3, :3] = cv2.Rodrigues(np.array(j["axis"], dtype=np.float64) * float(q))[0]
        m = j["T"] @ R @ m
        link = j["parent"]
    return m


def tips(qa):
    out = {}
    for side in ("left", "right"):
        t = chain(f"pincer_{side}_finger_tip", qa)
        P = []
        for box in root.find(f"link[@name='pincer_{side}_finger_tip']").findall("collision"):
            c = np.array([float(v) for v in box.find("origin").get("xyz").split()])
            s = np.array([float(v) for v in box.find("geometry/box").get("size").split()])
            corners = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * s / 2 + c
            P += list((t[:3, :3] @ corners.T).T + t[:3, 3])
        out[side] = np.array(P) * 1000
    gap = out["right"][:, 0].min() - out["left"][:, 0].max()
    return gap, max(out["left"][:, 2].max(), out["right"][:, 2].max())


cam = chain("arm_color_camera", 0)
print("color camera in link7: xyz mm", np.round(cam[:3, 3] * 1000, 1), "z axis", np.round(cam[:3, 2], 3))
for qa in np.linspace(-0.42, 0.80, 13):
    g, z = tips(qa)
    print(f"q {qa:+.2f}: gap {g:6.1f} mm, tip {z:6.1f} mm below the flange")
