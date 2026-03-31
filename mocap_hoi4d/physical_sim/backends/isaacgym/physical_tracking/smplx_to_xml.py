#!/usr/bin/env python3
"""Standalone SMPLX → MuJoCo/MJCF XML conversion.

Extracts and reimplements the core logic from SMPLSim's SMPL_Robot pipeline
so that we no longer depend on the SMPLSim package (which pulls in gymnasium,
mujoco, imageio, etc.).

Usage:
    python -m mocap_hoi4d.isaacgym_test.smplx_to_xml \
        --smpl-model-path ~/work/assets/smpl-models \
        --betas-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
        --output humanoid_test.xml
"""
from __future__ import annotations

import argparse
import os
import sys
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from lxml import etree
from lxml.etree import Element, SubElement, XMLParser, parse
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as sRot
import smplx as smplx_lib

# ---------------------------------------------------------------------------
# Joint name definitions (from SMPLSim's smpl_joint_names.py)
# ---------------------------------------------------------------------------

SMPLH_BONE_ORDER_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine",
    "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax",
    "R_Thorax", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist",
    "L_Index1", "L_Index2", "L_Index3",
    "L_Middle1", "L_Middle2", "L_Middle3",
    "L_Pinky1", "L_Pinky2", "L_Pinky3",
    "L_Ring1", "L_Ring2", "L_Ring3",
    "L_Thumb1", "L_Thumb2", "L_Thumb3",
    "R_Index1", "R_Index2", "R_Index3",
    "R_Middle1", "R_Middle2", "R_Middle3",
    "R_Pinky1", "R_Pinky2", "R_Pinky3",
    "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
]

SMPLX_BONE_ORDER_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine",
    "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax",
    "R_Thorax", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist",
    "Jaw", "L_Eye_Smplhf", "R_Eye_Smplhf",
    "L_Index1", "L_Index2", "L_Index3",
    "L_Middle1", "L_Middle2", "L_Middle3",
    "L_Pinky1", "L_Pinky2", "L_Pinky3",
    "L_Ring1", "L_Ring2", "L_Ring3",
    "L_Thumb1", "L_Thumb2", "L_Thumb3",
    "R_Index1", "R_Index2", "R_Index3",
    "R_Middle1", "R_Middle2", "R_Middle3",
    "R_Pinky1", "R_Pinky2", "R_Pinky3",
    "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
    # 57+ are landmarks (nose, eyes, ears, toes, fingertips, face) — unused
]

# ---------------------------------------------------------------------------
# Geometry type per bone
# ---------------------------------------------------------------------------

GEOM_TYPES = {
    "Pelvis": "sphere", "L_Hip": "capsule", "L_Knee": "capsule",
    "L_Ankle": "box", "L_Toe": "box", "R_Hip": "capsule",
    "R_Knee": "capsule", "R_Ankle": "box", "R_Toe": "box",
    "Torso": "capsule", "Spine": "capsule", "Chest": "capsule",
    "Neck": "capsule", "Head": "sphere",
    "L_Thorax": "capsule", "L_Shoulder": "capsule", "L_Elbow": "capsule",
    "L_Wrist": "capsule", "L_Hand": "sphere",
    "R_Thorax": "capsule", "R_Shoulder": "capsule", "R_Elbow": "capsule",
    "R_Wrist": "capsule", "R_Hand": "sphere",
    "L_Index1": "capsule", "L_Index2": "capsule", "L_Index3": "capsule",
    "L_Middle1": "capsule", "L_Middle2": "capsule", "L_Middle3": "capsule",
    "L_Pinky1": "capsule", "L_Pinky2": "capsule", "L_Pinky3": "capsule",
    "L_Ring1": "capsule", "L_Ring2": "capsule", "L_Ring3": "capsule",
    "L_Thumb1": "capsule", "L_Thumb2": "capsule", "L_Thumb3": "capsule",
    "R_Index1": "capsule", "R_Index2": "capsule", "R_Index3": "capsule",
    "R_Middle1": "capsule", "R_Middle2": "capsule", "R_Middle3": "capsule",
    "R_Pinky1": "capsule", "R_Pinky2": "capsule", "R_Pinky3": "capsule",
    "R_Ring1": "capsule", "R_Ring2": "capsule", "R_Ring3": "capsule",
    "R_Thumb1": "capsule", "R_Thumb2": "capsule", "R_Thumb3": "capsule",
}

# PHC gains: [KP, KD, gear, max_torque]
GAINS_PHC = {
    "L_Hip": [800, 80, 1, 500], "L_Knee": [800, 80, 1, 500],
    "L_Ankle": [800, 80, 1, 500], "L_Toe": [500, 50, 1, 500],
    "R_Hip": [800, 80, 1, 500], "R_Knee": [800, 80, 1, 500],
    "R_Ankle": [800, 80, 1, 500], "R_Toe": [500, 50, 1, 500],
    "Torso": [1000, 100, 1, 500], "Spine": [1000, 100, 1, 500],
    "Chest": [1000, 100, 1, 500], "Neck": [500, 50, 1, 250],
    "Head": [500, 50, 1, 250],
    "L_Thorax": [500, 50, 1, 500], "L_Shoulder": [500, 50, 1, 500],
    "L_Elbow": [500, 50, 1, 150], "L_Wrist": [300, 30, 1, 150],
    "L_Hand": [300, 30, 1, 150],
    "R_Thorax": [500, 50, 1, 150], "R_Shoulder": [500, 50, 1, 250],
    "R_Elbow": [500, 50, 1, 150], "R_Wrist": [300, 30, 1, 150],
    "R_Hand": [300, 30, 1, 150],
    "L_Index1": [100, 10, 1, 150], "L_Index2": [100, 10, 1, 150],
    "L_Index3": [100, 10, 1, 150], "L_Middle1": [100, 10, 1, 150],
    "L_Middle2": [100, 10, 1, 150], "L_Middle3": [100, 10, 1, 150],
    "L_Pinky1": [100, 10, 1, 150], "L_Pinky2": [100, 10, 1, 150],
    "L_Pinky3": [100, 10, 1, 150], "L_Ring1": [100, 10, 1, 150],
    "L_Ring2": [100, 10, 1, 150], "L_Ring3": [100, 10, 1, 150],
    "L_Thumb1": [100, 10, 1, 150], "L_Thumb2": [100, 10, 1, 150],
    "L_Thumb3": [100, 10, 1, 150], "R_Index1": [100, 10, 1, 150],
    "R_Index2": [100, 10, 1, 150], "R_Index3": [100, 10, 1, 150],
    "R_Middle1": [100, 10, 1, 150], "R_Middle2": [100, 10, 1, 150],
    "R_Middle3": [100, 10, 1, 150], "R_Pinky1": [100, 10, 1, 150],
    "R_Pinky2": [100, 10, 1, 150], "R_Pinky3": [100, 10, 1, 150],
    "R_Ring1": [100, 10, 1, 150], "R_Ring2": [100, 10, 1, 150],
    "R_Ring3": [100, 10, 1, 150], "R_Thumb1": [100, 10, 1, 150],
    "R_Thumb2": [100, 10, 1, 150], "R_Thumb3": [100, 10, 1, 150],
}

# ---------------------------------------------------------------------------
# MuJoCo XML template (inlined from humanoid_template_local.xml)
# ---------------------------------------------------------------------------

HUMANOID_TEMPLATE_XML = b"""\
<mujoco model="humanoid">
  <compiler coordinate="local"/>
  <default>
    <joint damping="0.0" armature="0.01" stiffness="0.0" limited="true"/>
    <geom conaffinity="1" condim="3" contype="7" margin="0.001" rgba="0.8 0.6 .4 1"/>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".4 .5 .6" rgb2="0 0 0" width="100" height="100"/>
    <texture builtin="flat" height="1278" mark="cross" markrgb="1 1 1" name="texgeom" random="0.01" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" type="cube" width="127"/>
    <texture builtin="checker" height="100" name="texplane" rgb1="0 0 0" rgb2="0.8 0.8 0.8" type="2d" width="100"/>
    <material name="MatPlane" reflectance="0.5" shininess="1" specular="1" texrepeat="60 60" texture="texplane"/>
    <material name="geom" texture="texgeom" texuniform="true"/>
  </asset>
  <worldbody>
    <light cutoff="100" diffuse="1 1 1" dir="-0 0 -1.3" directional="true" exponent="1" pos="0 0 1.3" specular=".1 .1 .1"/>
    <geom conaffinity="1" condim="3" name="floor" pos="0 0 0" rgba="0.8 0.9 0.8 1" size="100 100 .2" type="plane" material="MatPlane"/>
  </worldbody>
  <actuator/>
  <contact/>
  <sensor/>
</mujoco>
"""


# ===========================================================================
# Step 1: SMPLX forward kinematics → joint offsets
# ===========================================================================

def smplx_get_offsets(
    smpl_model_path: str,
    betas: torch.Tensor,
    gender: str = "neutral",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str],
           Dict[str, np.ndarray], Dict[str, Optional[str]],
           List[str], Dict[str, np.ndarray]]:
    """Run SMPLX forward pass in zero pose and extract joint offsets.

    Returns (verts, joints, skin_weights, joint_names,
             joint_offsets, parents_dict, channels, joint_range).
    """
    model = smplx_lib.create(
        smpl_model_path,
        model_type="smplx",
        gender=gender,
        use_pca=False,
        create_transl=False,
        flat_hand_mean=True,
        num_betas=20,
    )

    # Pad betas to 20 dims
    if betas.shape[-1] < 20:
        betas = torch.cat([betas, torch.zeros(1, 20 - betas.shape[-1])], dim=-1)

    # Joint names & axes/ranges (same as SMPLX_Parser.__init__)
    joint_names_used = SMPLH_BONE_ORDER_NAMES  # 52 joints (skip Jaw, L/R_Eye_Smplhf)
    joint_axes = {x: np.identity(3) for x in joint_names_used}
    joint_dofs = {x: ["x", "y", "z"] for x in joint_names_used}
    joint_range = {
        x: np.hstack([np.ones([3, 1]) * -np.pi, np.ones([3, 1]) * np.pi])
        for x in joint_names_used
    }
    joint_range["L_Elbow"] = joint_range["L_Elbow"] * 4
    joint_range["R_Elbow"] = joint_range["R_Elbow"] * 4

    # Zero pose → forward pass
    zero_pose = torch.zeros(1, 156).float()
    body_pose = zero_pose[:, 3:66]
    global_orient = zero_pose[:, :3]
    left_hand_pose = zero_pose[:, 66:111]
    right_hand_pose = zero_pose[:, 111:156]

    with torch.no_grad():
        output = model(
            body_pose=body_pose,
            global_orient=global_orient,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            betas=betas,
        )
    verts = output.vertices[0]  # (V, 3)
    Jtr = output.joints[0]     # (J, 3)

    all_joint_names = SMPLX_BONE_ORDER_NAMES
    smpl_joint_parents = model.parents.cpu().numpy()

    joint_pos = Jtr.numpy()
    # Compute per-joint offsets relative to parent
    joint_offsets = {}
    for c, p in enumerate(smpl_joint_parents):
        name = all_joint_names[c] if c < len(all_joint_names) else f"joint_{c}"
        if name not in joint_names_used:
            continue
        if c > 0:
            joint_offsets[name] = joint_pos[c] - joint_pos[p]
        else:
            joint_offsets[name] = joint_pos[c]

    parents_dict = {}
    for c, p in enumerate(smpl_joint_parents):
        name = all_joint_names[c] if c < len(all_joint_names) else f"joint_{c}"
        parent_name = all_joint_names[p] if p >= 0 and p < len(all_joint_names) else None
        if name in joint_names_used and parent_name in joint_names_used:
            parents_dict[name] = parent_name

    # Pick only the joints we use
    joint_pick_idx = [SMPLX_BONE_ORDER_NAMES.index(i) for i in SMPLH_BONE_ORDER_NAMES]
    joint_pos_used = joint_pos[joint_pick_idx]

    # Skin weights — only the columns we use (skip Jaw/L_Eye/R_Eye = indices 22,23,24)
    parents_to_use = np.concatenate([np.arange(0, 22), np.arange(25, 55)])
    skin_weights = model.lbs_weights.numpy()[:, parents_to_use]

    channels = ["x", "y", "z"]

    return (
        verts.numpy(),
        joint_pos_used,
        skin_weights,
        joint_names_used,
        joint_offsets,
        parents_dict,
        channels,
        joint_range,
    )


# ===========================================================================
# Step 2: Compute ConvexHull geometry dict per joint
# ===========================================================================

def get_geom_dict(
    smpl_verts: np.ndarray,
    smpl_jts: np.ndarray,
    skin_weights: np.ndarray,
    joint_names: List[str],
) -> Dict[str, dict]:
    """Compute ConvexHull volume + normalized vertices for each joint."""
    vert_to_joint = skin_weights.argmax(axis=1)
    hull_dict = {}
    for jind, jname in enumerate(joint_names):
        vind = np.where(vert_to_joint == jind)[0]
        if len(vind) == 0:
            print(f"  [warn] {jname} has no vertices!")
            continue
        norm_verts = smpl_verts[vind] - smpl_jts[jind]
        hull = ConvexHull(norm_verts)
        hull_dict[jname] = {
            "norm_hull": hull,
            "norm_verts": torch.from_numpy(norm_verts).float(),
            "verts": smpl_verts[vind],
            "volume": hull.volume,
        }
    return hull_dict


# ===========================================================================
# Step 3: Update joint limits
# ===========================================================================

def update_joint_limits(joint_range: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Apply physically-motivated joint limits (non-upright, i.e. Y-up rest)."""
    pi = np.pi
    joint_range["Head"][:] = np.array([[-pi/2, pi/2]] * 3)
    for name in ["Chest", "Spine", "Torso"]:
        joint_range[name][:] = np.array([[-pi/3, pi/3]] * 3)
    for name in ["L_Thorax", "R_Thorax", "L_Shoulder", "R_Shoulder"]:
        joint_range[name][:] = np.array([[-pi, pi]] * 3)
    for name in ["L_Hip", "R_Hip"]:
        joint_range[name][:] = np.array([[-pi/2, pi/2]] * 3)
    joint_range["L_Knee"] = np.array([[-pi, pi], [-pi/32, pi/32], [-pi/32, pi/32]])
    joint_range["R_Knee"] = np.array([[-pi, pi], [-pi/32, pi/32], [-pi/32, pi/32]])
    for name in ["L_Ankle", "R_Ankle"]:
        joint_range[name][:] = np.array([[-pi/2, pi/2]] * 3)
    for name in ["L_Toe", "R_Toe"]:
        joint_range[name] = np.array([[-pi/2, pi/2], [-pi/4, pi/4], [-pi/4, pi/4]])
    return joint_range


# ===========================================================================
# Step 4: Bone tree → MuJoCo XML
# ===========================================================================

class Bone:
    """A single bone / body in the kinematic tree."""

    def __init__(self):
        self.id = None
        self.name = None
        self.orient = np.identity(3)
        self.dof_index: List[int] = []
        self.channels: List[str] = []
        self.lb: np.ndarray = np.array([])
        self.ub: np.ndarray = np.array([])
        self.parent: Optional["Bone"] = None
        self.child: List["Bone"] = []
        self.offset = np.zeros(3)
        self.pos = np.zeros(3)
        self.end = np.zeros(3)


class SkeletonBuilder:
    """Builds a MuJoCo XML skeleton from SMPLX joint offsets.

    This is a standalone reimplementation of SMPLSim's ``Skeleton`` class,
    restricted to the non-mesh / non-upright / isaacgym path.
    """

    def __init__(self):
        self.bones: List[Bone] = []
        self.name2bone: Dict[str, Bone] = {}
        self.root: Optional[Bone] = None
        self.hull_dict: Dict[str, dict] = {}
        self.size_buffer: Dict[str, np.ndarray] = {}

    def load_from_offsets(
        self,
        offsets: Dict[str, np.ndarray],
        parents: Dict[str, Optional[str]],
        joint_range: Dict[str, np.ndarray],
        hull_dict: Dict[str, dict],
        *,
        channels: List[str] = None,
        freeze_hand: bool = False,
        box_body: bool = True,
        big_ankle: bool = True,
        real_weight: bool = True,
        real_weight_porpotion_capsules: bool = True,
        real_weight_porpotion_boxes: bool = True,
        sim: str = "isaacgym",
    ) -> None:
        if channels is None:
            channels = ["x", "y", "z"]
        self.hull_dict = hull_dict
        self.freeze_hand = freeze_hand
        self.box_body = box_body
        self.big_ankle = big_ankle
        self.real_weight = real_weight
        self.real_weight_porpotion_capsules = real_weight_porpotion_capsules
        self.real_weight_porpotion_boxes = real_weight_porpotion_boxes
        self.sim = sim

        dof_ind = {"x": 0, "y": 1, "z": 2}
        joint_names = list(offsets.keys())

        # Root bone
        self.root = Bone()
        self.root.id = 0
        self.root.name = joint_names[0]
        self.root.channels = channels
        self.root.offset = offsets[self.root.name]
        self.name2bone[self.root.name] = self.root
        self.bones.append(self.root)

        # Child bones
        for i, jname in enumerate(joint_names[1:]):
            bone = Bone()
            bone.id = i + 1
            bone.name = jname
            bone.channels = channels
            bone.dof_index = [dof_ind[x] for x in bone.channels]
            bone.offset = np.array(offsets[jname])
            bone.lb = np.rad2deg(joint_range[jname][:, 0])
            bone.ub = np.rad2deg(joint_range[jname][:, 1])
            self.bones.append(bone)
            self.name2bone[jname] = bone

        # Build parent-child links
        for bone in self.bones[1:]:
            parent_name = parents.get(bone.name)
            if parent_name and parent_name in self.name2bone:
                bone_p = self.name2bone[parent_name]
                bone_p.child.append(bone)
                bone.parent = bone_p

        # Forward pass: set positions
        self._forward(self.root)
        for bone in self.bones:
            if len(bone.child) == 0:
                bone.end = bone.pos.copy() + 0.002
            else:
                bone.end = sum(bc.pos for bc in bone.child) / len(bone.child)

    def _forward(self, bone: Bone):
        bone.pos = bone.offset
        for bc in bone.child:
            self._forward(bc)

    # -----------------------------------------------------------------------
    # XML generation
    # -----------------------------------------------------------------------

    EXCLUDE_CONTACTS = [
        ("Torso", "Chest"), ("Head", "Chest"),
        ("R_Knee", "R_Toe"), ("R_Knee", "L_Ankle"), ("R_Knee", "L_Toe"),
        ("L_Knee", "L_Toe"), ("L_Knee", "R_Ankle"), ("L_Knee", "R_Toe"),
        ("L_Shoulder", "Chest"), ("R_Shoulder", "Chest"),
    ]

    def build_xml_tree(self) -> etree._ElementTree:
        """Construct and return the full MuJoCo XML ElementTree."""
        parser = XMLParser(remove_blank_text=True)
        tree = parse(BytesIO(HUMANOID_TEMPLATE_XML), parser=parser)
        worldbody = tree.getroot().find("worldbody")

        self.size_buffer = {}
        offset = np.zeros(3)
        self._write_bodynode(self.root, worldbody, offset)

        # Actuators
        actuators = tree.getroot().find("actuator")
        joints = worldbody.findall(".//joint")
        for joint in joints:
            name = joint.attrib["name"]
            attr = {"name": name, "joint": name, "gear": "500"}
            SubElement(actuators, "motor", attr)

        # bump buffer
        SubElement(tree.getroot(), "size", {"njmax": "700", "nconmax": "700"})

        # Excluded contacts
        c_node = tree.getroot().find("contact")
        for b1, b2 in self.EXCLUDE_CONTACTS:
            SubElement(c_node, "exclude", {"body1": b1, "body2": b2})

        return tree

    def write_xml(self, fname: str) -> None:
        tree = self.build_xml_tree()
        tree.write(fname, pretty_print=True)

    def write_str(self) -> bytes:
        tree = self.build_xml_tree()
        return etree.tostring(tree, pretty_print=False)

    # -----------------------------------------------------------------------

    def _write_bodynode(self, bone: Bone, parent_node, offset: np.ndarray):
        attr = {
            "name": bone.name,
            "pos": "{:.4f} {:.4f} {:.4f}".format(*(bone.pos + offset)),
        }
        node = SubElement(parent_node, "body", attr)

        # Joints
        if bone.parent is None:
            SubElement(node, "freejoint", {"name": bone.name})
        else:
            for i, ind in enumerate(bone.dof_index):
                axis = bone.orient[:, ind]
                dof_name = ["x", "y", "z"]
                # In local coordinate mode, joint pos is relative to
                # the body origin — always (0,0,0).
                j_attr = {
                    "name": f"{bone.name}_{dof_name[ind]}",
                    "type": "hinge",
                    "pos": "0 0 0",
                    "axis": "{:g} {:g} {:g}".format(*axis),
                    "stiffness": str(GAINS_PHC[bone.name][0]),
                    "damping": str(GAINS_PHC[bone.name][1]),
                    "armature": "0.02",
                }
                if i < len(bone.lb):
                    j_attr["range"] = "{:.4f} {:.4f}".format(bone.lb[i], bone.ub[i])
                else:
                    j_attr["range"] = "-180.0 180.0"
                SubElement(node, "joint", j_attr)

        # Geometry
        self._write_geom(bone, node, offset)

        # Children
        for bc in bone.child:
            self._write_bodynode(bc, node, offset)

    def _write_geom(self, bone: Bone, node, offset: np.ndarray):
        # Override geometry types based on config
        geom_types = dict(GEOM_TYPES)
        if not self.freeze_hand:
            geom_types["L_Hand"] = "box"
            geom_types["R_Hand"] = "box"
        if self.box_body:
            geom_types["Head"] = "box"
            geom_types["Pelvis"] = "box"
        geom_types["L_Wrist"] = "box"
        geom_types["R_Wrist"] = "box"

        g_attr = {}
        g_attr["type"] = geom_types[bone.name]
        g_attr["contype"] = "1"
        g_attr["conaffinity"] = "1"
        base_density = 1000 if self.real_weight else 500
        g_attr["density"] = str(base_density)

        e1 = np.zeros(3)
        e2 = bone.end.copy() + offset
        sep = 0.45 if bone.name in ("Torso", "Chest", "Spine") else 0.2
        e1 += e2 * sep
        e2 -= e2 * sep

        hull_params = self.hull_dict[bone.name]

        if g_attr["type"] == "capsule":
            g_attr["fromto"] = "{:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}".format(
                *np.concatenate([e1, e2]))
            side_len = np.linalg.norm(e2 - e1)
            roots = np.polynomial.polynomial.Polynomial(
                [-hull_params["volume"], 0, side_len * np.pi, 4/3 * np.pi]
            ).roots()
            real_valued = roots.real[abs(roots.imag) < 1e-5]
            real_valued = real_valued[real_valued > 0]

            if bone.name in ("Torso", "Spine", "L_Hip", "R_Hip"):
                real_valued *= 0.7
                if self.real_weight_porpotion_capsules:
                    g_attr["density"] = str(round((1 / 0.7**2) * base_density, 6))
            if bone.name == "Chest":
                real_valued *= 0.7
                if self.real_weight_porpotion_capsules:
                    g_attr["density"] = str(round((1 / 0.7**2) * base_density, 6))
            if bone.name in ("L_Knee", "R_Knee"):
                real_valued *= 0.9
                if self.real_weight_porpotion_capsules:
                    g_attr["density"] = str(round((1 / 0.9**2) * base_density, 6))

            g_attr["size"] = "{:.4f}".format(float(real_valued[0]) if len(real_valued) > 0 else 0.03)

        elif g_attr["type"] == "box":
            nv = hull_params["norm_verts"]

            # Default box computation (non-upright)
            pos = (e1 + e2) / 2
            min_verts = nv.min(dim=0).values
            max_verts = nv.max(dim=0).values
            size = (max_verts - min_verts).numpy()
            size[1] = hull_params["volume"] / (size[2] * size[0]) if (size[2] * size[0]) > 0 else size[1]
            size /= 2

            if bone.name in ("L_Toe", "R_Toe"):
                pos[1] = -bone.pos[1] / 2 - self.size_buffer.get(bone.parent.name, np.zeros(3))[1] + size[1]
                pos[0] = -bone.pos[0] / 2

            rot = np.array([1, 0, 0, 0])

            # big_ankle overrides ALL box bodies, not just ankle/toe
            if self.big_ankle:
                g_attr = {}
                min_verts_t = nv.min(dim=0).values
                max_verts_t = nv.max(dim=0).values
                size = (max_verts_t - min_verts_t).numpy()
                pos = ((max_verts_t + min_verts_t) / 2).numpy()
                size /= 2

                if bone.name in ("L_Toe", "R_Toe") and bone.parent:
                    pnv = self.hull_dict[bone.parent.name]["norm_verts"]
                    parent_min = pnv.min(dim=0).values
                    parent_max = pnv.max(dim=0).values
                    parent_pos = ((parent_max + parent_min) / 2).numpy()
                    pos[1] = float(parent_min[1]) - bone.pos[1] + size[1]
                    pos[0] = float(parent_pos[0]) - bone.pos[0]

                rot = np.array([1, 0, 0, 0])
                g_attr["type"] = "box"

            if bone.name == "Pelvis":
                size = size / 1.75
            if bone.name == "Head":
                size[0] /= 1.5
                size[2] /= 1.5
            if bone.name in ("L_Wrist", "R_Wrist"):
                size[0] /= 1.15
                size[1] /= 1.3
                size[1] /= 1.7

            if self.real_weight_porpotion_boxes:
                vol = float(size[0] * size[1] * size[2] * 8)
                if vol > 0:
                    g_attr["density"] = str(round(hull_params['volume'] / vol * base_density, 6))

            g_attr["pos"] = "{:.4f} {:.4f} {:.4f}".format(*pos)
            g_attr["size"] = "{:.4f} {:.4f} {:.4f}".format(*size)
            g_attr["quat"] = "{:.4f} {:.4f} {:.4f} {:.4f}".format(*rot)
            self.size_buffer[bone.name] = size

        elif g_attr["type"] == "sphere":
            pos = np.zeros(3)
            radius = float(np.cbrt(hull_params["volume"] * 3 / (4 * np.pi)))
            if bone.name == "Pelvis":
                radius *= 0.6
                if self.real_weight_porpotion_capsules:
                    g_attr["density"] = str(round((1 / 0.6**3) * base_density, 6))
            g_attr["size"] = "{:.4f}".format(radius)
            g_attr["pos"] = "{:.4f} {:.4f} {:.4f}".format(*pos)

        g_attr["name"] = bone.name
        SubElement(node, "geom", g_attr)


# ===========================================================================
# High-level API
# ===========================================================================

def smplx_to_humanoid_xml(
    smpl_model_path: str,
    betas: np.ndarray,
    output_path: str,
    gender: str = "neutral",
    sim: str = "isaacgym",
    rel_joint_lm: bool = False,
) -> Tuple[str, np.ndarray, float]:
    """Convert SMPLX betas to a MuJoCo/MJCF humanoid XML.

    Args:
        smpl_model_path: Path to directory containing ``smplx/`` subdirectory.
        betas: Shape parameters, shape (1, N) with N <= 20.
        output_path: Where to write the XML file.
        gender: "neutral", "male", or "female".
        sim: "isaacgym" or "mujoco".
        rel_joint_lm: Whether to apply physically-motivated joint limits.

    Returns:
        xml_path: Absolute path to the written XML.
        pelvis_offset: (3,) offset from SMPLX origin to Pelvis joint.
        height: Estimated humanoid height in meters.
    """
    betas_t = torch.tensor(betas[:1], dtype=torch.float32)

    print("  [1/4] Running SMPLX forward kinematics...")
    (verts, joints, skin_weights, joint_names,
     joint_offsets, parents_dict, channels, joint_range) = smplx_get_offsets(
        smpl_model_path, betas_t, gender=gender,
    )

    height = float(verts[:, 1].max() - verts[:, 1].min())
    print(f"  [2/4] Humanoid height: {height:.4f} m")

    print("  [2/4] Computing joint geometry (ConvexHull)...")
    hull_dict = get_geom_dict(verts, joints, skin_weights, joint_names)

    if rel_joint_lm:
        print("  [3/4] Updating joint limits...")
        joint_range = update_joint_limits(joint_range)
    else:
        print("  [3/4] Using default joint limits (rel_joint_lm=False)")

    print("  [4/4] Building XML skeleton...")
    skeleton = SkeletonBuilder()
    skeleton.load_from_offsets(
        joint_offsets, parents_dict, joint_range, hull_dict,
        channels=channels, sim=sim,
        freeze_hand=False, box_body=True, big_ankle=True,
        real_weight=True, real_weight_porpotion_capsules=True,
        real_weight_porpotion_boxes=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    skeleton.write_xml(output_path)
    print(f"  Wrote: {output_path}")

    # Parse pelvis offset from generated XML
    import xml.etree.ElementTree as ET
    tree = ET.parse(output_path)
    pelvis_body = tree.find(".//body[@name='Pelvis']")
    pelvis_offset = np.array([float(v) for v in pelvis_body.get("pos").split()])
    print(f"  Pelvis offset: {pelvis_offset}")

    return os.path.abspath(output_path), pelvis_offset, height


# ===========================================================================
# CLI test
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Standalone SMPLX → MuJoCo humanoid XML conversion")
    parser.add_argument("--smpl-model-path", required=True,
                        help="Path to SMPL model dir (containing smplx/ subdir)")
    parser.add_argument("--betas-file", required=True,
                        help="npz file containing 'betas' array")
    parser.add_argument("--output", default="humanoid_standalone.xml",
                        help="Output XML path")
    parser.add_argument("--gender", default="neutral",
                        choices=["neutral", "male", "female"])
    parser.add_argument("--compare-with-smplsim", action="store_true",
                        help="Also generate with SMPLSim and compare")
    args = parser.parse_args()

    # Load betas
    data = np.load(args.betas_file, allow_pickle=True)
    if "betas" in data:
        betas = data["betas"]
    else:
        raise KeyError(f"No 'betas' key in {args.betas_file}. Keys: {list(data.keys())}")

    smpl_model_path = os.path.expanduser(args.smpl_model_path)

    print("=" * 60)
    print("Standalone SMPLX → XML conversion")
    print("=" * 60)
    xml_path, pelvis_offset, height = smplx_to_humanoid_xml(
        smpl_model_path, betas, args.output, gender=args.gender,
    )
    print(f"\nResult: {xml_path}")
    print(f"  Height: {height:.4f} m")
    print(f"  Pelvis offset: {pelvis_offset}")

    if args.compare_with_smplsim:
        print("\n" + "=" * 60)
        print("SMPLSim reference generation")
        print("=" * 60)
        ref_output = args.output.replace(".xml", "_smplsim_ref.xml")
        _compare_with_smplsim(smpl_model_path, betas, ref_output)
        print(f"\nCompare:\n  Standalone: {xml_path}\n  SMPLSim:    {ref_output}")


def _compare_with_smplsim(smpl_model_path, betas, output_path):
    """Generate using the original SMPLSim SMPL_Robot for comparison."""
    import types
    smplsim_dir = os.path.expanduser("~/work/Projects/SMPLSim")
    stub_name = "smpl_sim"
    if stub_name not in sys.modules or not hasattr(sys.modules[stub_name], "__path__"):
        stub = types.ModuleType(stub_name)
        stub.__path__ = [os.path.join(smplsim_dir, "smpl_sim")]
        stub.__package__ = stub_name
        stub.__file__ = os.path.join(smplsim_dir, "smpl_sim", "__init__.py")
        sys.modules[stub_name] = stub
        sys.modules[f"{stub_name}.envs"] = types.ModuleType(f"{stub_name}.envs")
        if smplsim_dir not in sys.path:
            sys.path.insert(0, smplsim_dir)

    from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot

    smplx_dir = smpl_model_path
    if os.path.isdir(os.path.join(smpl_model_path, "smplx")):
        smplx_dir = os.path.join(smpl_model_path, "smplx")

    robot_cfg = {
        "mesh": False, "rel_joint_lm": False, "upright_start": False,
        "remove_toe": False, "real_weight": True,
        "real_weight_porpotion_capsules": True,
        "real_weight_porpotion_boxes": True,
        "replace_feet": True, "big_ankle": True,
        "freeze_hand": False, "box_body": True,
        "body_params": {}, "joint_params": {},
        "geom_params": {}, "actuator_params": {},
        "model": "smplx", "ball_joint": False,
        "create_vel_sensors": False, "sim": "isaacgym",
    }
    smpl_robot = SMPL_Robot(robot_cfg, data_dir=smplx_dir)
    betas_t = torch.tensor(betas[:1], dtype=torch.float32)
    smpl_robot.load_from_skeleton(betas=betas_t, gender=[0])
    print(f"  SMPLSim height: {smpl_robot.height:.4f} m")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    smpl_robot.write_xml(output_path)
    print(f"  Wrote: {output_path}")


if __name__ == "__main__":
    main()
