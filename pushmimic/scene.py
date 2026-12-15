# Copyright (c) 2026-2027 zh
"""内容：构建浮动基座与自由箱体场景，批量积分真实关节控制输入。"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout
import roborigo_description as rd

DT = .02
SUB = 4
NQ = 35
SIDES = ("left", "right")
XML = Path(os.environ["ROBORIGO_DESCRIPTION"]) / "assets/URDF_v0/mjcf/roborigo.xml"


def scene(mass=.5, slope=0.):
    if not (0 < mass <= 20 and 0 <= slope <= 20):
        raise ValueError("Invalid scenario")
    root = ET.parse(XML).getroot()
    root.find("compiler").set("meshdir", str(XML.parent.parent / "meshes"))
    angle = np.deg2rad(slope)
    option = root.find("option")
    option.set("gravity", f"{-9.81*np.sin(angle)} 0 {-9.81*np.cos(angle)}")
    option.set("timestep", str(DT/SUB))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 .1", rgba=".32 .36 .40 1")
    box = ET.SubElement(world, "body", name="box", pos=".45 0 .325")
    ET.SubElement(box, "freejoint")
    ET.SubElement(box, "geom", name="crate", type="box", size=".25 .25 .325", mass=str(mass),
                  priority="1", friction=".5 .005 .0001", rgba=".8 .48 .17 1")
    # 排除零位重叠的同侧膝踝碰撞，保留其他自碰撞。
    exclusions = ET.SubElement(root, "contact")
    for side, sign in zip(SIDES, (1, -1)):
        ET.SubElement(exclusions, "exclude", body1=side+"_knee_link", body2=side+"_ankle_roll_link")
        arm = world.find(f".//body[@name='{side}_elbow_pitch_link']")
        ET.SubElement(arm, "site", name=side, pos=f"-.01529 {sign*.01737} -.16716", size=".004")
    for act in root.find("actuator"):
        name = act.get("joint")
        kp, kd = rd.get_gains(name)
        joint = world.find(f".//joint[@name='{name}']")
        joint.set("armature", str(rd.get_actuator_group(name).armature))
        act.tag = "position"
        act.set("kp", str(kp))
        act.set("kv", str(kd))
        act.attrib.pop("ctrlrange")
        act.set("ctrllimited", "false")
    root.remove(root.find("sensor"))
    sensors = ET.SubElement(root, "sensor")
    for side in SIDES:
        ET.SubElement(sensors, "framepos", objtype="site", objname=side)
    for side in SIDES:
        ET.SubElement(sensors, "framepos", objtype="xbody", objname=side+"_ankle_roll_link")
    ET.SubElement(sensors, "framequat", objtype="xbody", objname="torso_link")
    for name in [s+"_elbow_pitch_link_collision_0" for s in SIDES]:
        ET.SubElement(sensors, "contact", geom1="crate", geom2=name, data="found", num="1")
    for geom in world.iter("geom"):
        name = geom.get("name", "")
        if "_collision_" in name and "elbow_pitch" not in name:
            ET.SubElement(sensors, "contact", geom1="crate", geom2=name, data="found", num="1")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nq, model.nv, model.nu) != (35, 33, 21) or not np.array_equal(model.actuator_trnid[:,0], np.arange(1,22)):
        raise ValueError("Unexpected joint layout")
    return model


class Physics:
    def __init__(self, model, threads=4):
        self.pool = Rollout(nthread=threads)
        self.data = [mj.MjData(model) for _ in range(threads)]

    def run(self, models, state, targets):
        # 状态顺序为时间、广义位置、广义速度。传感器记录积分前的接触。
        control = np.repeat(targets, SUB, axis=1)
        states, sensors = self.pool.rollout(models, self.data, state, control)
        out = sensors[:, SUB-1::SUB].copy()
        out[...,16:] = sensors[...,16:].reshape(*targets.shape[:2], SUB, -1).max(2)
        return states[:, SUB-1::SUB], out
