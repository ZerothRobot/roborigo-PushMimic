# Copyright (c) 2026-2027 zh
"""内容：构建 G1 双平板手模型和坡面坐标系下的自由箱体。"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .assets import XML

SIDES = ("left", "right")
# 广义位置依次为浮动基座、左右腿与腰、左右臂及各自的被动铰链、箱体。
Q = np.r_[7:25, 26:31]
V = Q - 1
DT = 0.02
SUB = 4
NQ = 39
NV = 37


def build(mass=10.0, slope=0.0, *, mocap=False, ramp=False):
    root = ET.parse(XML).getroot()
    root.find("compiler").set("meshdir", str(XML.resolve().parent / "meshes"))
    world = root.find("worldbody")
    for b in world.findall("body"):
        if b.get("name") != "pelvis":
            world.remove(b)
    for side in SIDES:
        wrist = world.find(f".//body[@name='{side}_wrist_roll_rubber_hand']")
        for g in wrist.findall("geom"):
            wrist.remove(g)
        wrist.find("inertial").set("mass", ".20")
        ET.SubElement(wrist, "geom", type="capsule", fromto="0 0 0 .118 0 0", size=".022")
        plate = ET.SubElement(wrist, "body", name=side + "_plate", pos=".15 0 0")
        ET.SubElement(
            plate,
            "joint",
            name=side + "_hinge",
            axis="0 1 0",
            limited="true",
            range="-1.1 1.1",
            damping=".15",
            armature=".002",
        )
        ET.SubElement(
            plate,
            "geom",
            name=side + "_face",
            type="box",
            size=".009 .05 .065",
            mass=".16",
            pos=".012 0 0",
            rgba=".1 .4 .7 1",
        )
        ET.SubElement(plate, "site", name=side, pos=".021 0 0", size=".004")
    # 关节执行器采用 PD 控制。保留源模型的力矩上限。
    acts = root.find("actuator")
    for act in list(acts):
        name = act.get("joint")
        joint = world.find(f".//joint[@name='{name}']")
        if joint is None:
            acts.remove(act)
            continue
        kp, kd = {
            "leg_motor": (300, 10),
            "ankle_motor": (105, 4),
            "arm_motor": (90, 3),
            "waist_motor": (120, 4),
        }[joint.get("class")]
        act.tag = "position"
        act.set("kp", str(kp))
        act.set("kv", str(kd))
        act.set("forcerange", act.attrib.pop("ctrlrange"))
    angle = np.deg2rad(slope)
    if ramp:
        center = f"{0.1 * np.sin(angle)} 0 {-0.1 * np.cos(angle)}"
        quat = f"{np.cos(angle / 2)} 0 {-np.sin(angle / 2)} 0"
        ET.SubElement(
            world,
            "geom",
            name="floor",
            type="box",
            size="7 3 .1",
            pos=center,
            quat=quat,
        )
    else:
        ET.SubElement(
            world,
            "geom",
            name="floor",
            type="plane",
            size="0 0 .1",
            rgba=".3 .34 .39 1",
        )
    box = ET.SubElement(world, "body", name="box", pos="1 0 .5")
    ET.SubElement(box, "freejoint")
    ET.SubElement(
        box,
        "geom",
        name="crate",
        type="box",
        size=".45 .45 .5",
        mass=str(mass),
        priority="1",
        friction=".5 .005 .0001",
        rgba=".7 .34 .12 1",
    )
    root.remove(root.find("sensor"))
    sensors = ET.SubElement(root, "sensor")
    for side in SIDES:
        ET.SubElement(sensors, "framepos", objtype="site", objname=side)
    for side in SIDES:
        ET.SubElement(sensors, "framepos", objtype="xbody", objname=side + "_ankle_roll_link")
    ET.SubElement(sensors, "framequat", objtype="xbody", objname="torso_link")
    for side in SIDES:
        ET.SubElement(
            sensors,
            "contact",
            geom1="crate",
            geom2=side + "_face",
            data="found",
            num="1",
        )
    for i, geom in enumerate(world.find("body").iter("geom")):
        if geom.get("contype") == "0" or geom.get("name", "").endswith("_face"):
            continue
        geom.set("name", f"collision_{i}")
        ET.SubElement(
            sensors,
            "contact",
            geom1="crate",
            geom2=f"collision_{i}",
            data="found",
            num="1",
        )
    if mocap:
        for kind in ("jointpos", "jointvel"):
            for act in acts:
                ET.SubElement(sensors, kind, joint=act.get("joint"))
        ET.SubElement(sensors, "gyro", site="imu")
        ET.SubElement(sensors, "framequat", objtype="site", objname="imu")
        for name in ("torso_link", "box"):
            for kind in ("framepos", "framequat"):
                ET.SubElement(sensors, kind, objtype="xbody", objname=name)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    angle = 0 if ramp else angle
    m.opt.gravity[:] = [-9.81 * np.sin(angle), 0, -9.81 * np.cos(angle)]
    m.opt.timestep = DT / SUB
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if (m.nq, m.nv, m.nu) != (NQ, NV, 23) or not np.array_equal(m.jnt_qposadr[m.actuator_trnid[:, 0]], Q):
        raise ValueError("Invalid G1 joint order")
    return m
