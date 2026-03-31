"""Reference motion library for physical tracking.

Loads motion data (JSON format with per-joint quaternions), parses the
humanoid skeleton from MJCF XML, computes forward kinematics, and provides
interpolated state queries for the RL environment.

Coordinate system: Y-up (OpenGL convention).
"""
from typing import Optional, Sequence, Union, List, Dict, Tuple
import os
import json
import torch
import numpy as np
from collections import namedtuple
import scipy.ndimage.filters as filters

from .utils import quat2expmap, quatconj, quatmultiply, slerp, rotatepoint

UP_AXIS = 1  # Y-up

Skeleton = namedtuple("Skeleton", "nodes parents trans rot free_root dofs")
Motion = namedtuple("Motion", "fps pos orient ang_vel lin_vel local_q local_p local_vel")


# ---------------------------------------------------------------------------
# MJCF skeleton parser
# ---------------------------------------------------------------------------

import xml.etree.ElementTree as XMLParser


def load_mjcf(filename: Union[str, Sequence[str]]) -> Skeleton:
    if isinstance(filename, str):
        filename = [filename]

    nodes, parents = [], []
    t, r = [], []
    dofs = []
    dof_offset = [0]

    def parse(node, pid):
        n = node.attrib.get("name")
        p = np.array(list(map(float, node.attrib.get("pos", "0 0 0").split())))
        q = node.attrib.get("quat")
        if q is None:
            q = [0.0, 0.0, 0.0, 1.0]
        else:
            q = list(map(float, q.split()))
            q = [q[1], q[2], q[3], q[0]]  # wxyz → xyzw
        nodes.append(n)
        parents.append(pid)
        t.append(p)
        r.append(q)
        nid = len(nodes) - 1
        has_dof = False
        for joint in node.findall("joint"):
            if joint.attrib.get("type") == "free":
                continue
            has_dof = True
            assert "axis" in joint.attrib, joint.attrib.get("name")
            axis = list(map(int, joint.attrib.get("axis").split()))
            assert sum(axis) == 1 and 1 in axis, joint.attrib.get("name")
            jrange = list(map(float, joint.attrib.get("range").split()))
            dofs.append((joint.attrib.get("name"), nid, dof_offset[0] * 3 + axis.index(1), jrange[0], jrange[1]))
        dof_offset[0] += int(has_dof)
        for child in node.findall("body"):
            parse(child, nid)

    free_root = []
    for f in filename:
        if not f.endswith(".xml"):
            f = ".".join(f.split(".")[:-1] + ["xml"])
        tree = XMLParser.parse(f)
        doc = tree.getroot()
        world = doc.find("worldbody")
        root = world.find("body")
        freejoint = root.find("freejoint")
        if freejoint is None:
            basejoint = root.findall("joint")
            if basejoint and basejoint[0].attrib.get("type") == "free":
                freejoint = basejoint
        free_root.append(freejoint is not None)
        parse(root, -1)

    return Skeleton(
        nodes=nodes, parents=parents,
        trans=torch.from_numpy(np.array(t, dtype=float)),
        rot=torch.from_numpy(np.array(r, dtype=float)),
        free_root=free_root, dofs=dofs,
    )


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

def compute_motion(fps: int, skeleton: Skeleton, local_q, local_p):
    orient, pos = [], []
    root_idx = 0
    root = 0
    for nid in range(len(skeleton.nodes)):
        pid = skeleton.parents[nid]
        if pid == -1:
            orient.append(quatmultiply(skeleton.rot[nid], local_q[:, nid]))
            pos.append(rotatepoint(skeleton.rot[nid].unsqueeze(0), local_p[:, nid]))
            if not skeleton.free_root[root_idx]:
                pos[-1] += skeleton.trans[nid].unsqueeze(0)
            root_idx += 1
            root = nid
        else:
            q = quatmultiply(orient[pid], skeleton.rot[nid])
            orient.append(quatmultiply(q, local_q[:, nid]))
            pos.append(pos[pid] + rotatepoint(orient[pid], local_p[:, nid] + skeleton.trans[nid].unsqueeze(0)))

    orient = torch.stack(orient, 1)
    pos = torch.stack(pos, 1)

    dq = quatmultiply(orient[1:], quatconj(orient[:-1]))
    ang_vel = quat2expmap(dq).mul_(fps)
    ang_vel = torch.cat((ang_vel, torch.zeros_like(ang_vel[-1:])), 0)
    ang_vel = torch.from_numpy(
        filters.gaussian_filter1d(ang_vel.numpy(), 2, axis=0, mode="nearest")
    )

    lin_vel = torch.from_numpy(
        filters.gaussian_filter1d(np.gradient(pos.numpy(), axis=0), 2, axis=0, mode="nearest")
    ).mul_(fps)

    dq = quatmultiply(quatconj(local_q[:-1]), local_q[1:])
    local_ang_vel = quat2expmap(dq).mul_(fps)
    local_p = local_p.clone()
    local_p[:, root] = 0
    local_lin_vel = (local_p[1:] - local_p[:-1]).mul_(fps)
    local_vel = local_ang_vel + local_lin_vel
    local_vel = torch.cat((local_vel, local_vel[-1:]))

    return Motion(
        fps=fps,
        pos=pos.to(torch.float),
        orient=orient.to(torch.float),
        ang_vel=ang_vel.to(torch.float),
        lin_vel=lin_vel.to(torch.float),
        local_q=local_q.to(torch.float),
        local_p=local_p.to(torch.float),
        local_vel=local_vel.to(torch.float),
    )


# ---------------------------------------------------------------------------
# Reference motion library
# ---------------------------------------------------------------------------

class ReferenceMotion:
    def __init__(
        self,
        motion_file: str,
        character_model: Union[str, Sequence[str]],
        key_links: Optional[Sequence[int]] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device
        self.motion = []
        self.motion_length = []
        self.motion_weight = []

        self.skeleton = load_mjcf(character_model)
        self.dofs = [d[2] for d in self.skeleton.dofs]
        if key_links is None:
            key_links = list(np.arange(len(self.skeleton.nodes)))

        controllable_links = sorted(set(d[1] for d in self.skeleton.dofs))
        self.load_motions(motion_file, self.skeleton, controllable_links, key_links)
        self.prepare_data()

    def prepare_data(self):
        self.motion_link_pos_tensor = torch.cat([m[0] for m in self.motion]).to(self.device)
        self.motion_link_orient_tensor = torch.cat([m[1] for m in self.motion]).to(self.device)
        self.motion_link_vel_tensor = torch.cat(
            (torch.cat([m[2] for m in self.motion]), torch.cat([m[3] for m in self.motion])), -1
        ).to(self.device)
        self.motion_joint_q_tensor = torch.cat([m[4] for m in self.motion]).to(self.device)
        self.motion_joint_p_tensor = torch.cat([m[5] for m in self.motion]).to(self.device)
        self.motion_joint_vel_tensor = torch.cat([m[6] for m in self.motion]).to(self.device)
        self.motion_dt_tensor = torch.tensor([m[7] for m in self.motion], dtype=torch.float, device=self.device)
        self.motion_n_frames_tensor = torch.tensor(
            [m[0].size(0) - 1 for m in self.motion], dtype=torch.int, device=self.device
        )
        self.motion_length = np.array([m[7] * (m[0].size(0) - 1) for m in self.motion])
        self.motion_length_tensor = torch.from_numpy(self.motion_length).to(device=self.device, dtype=torch.float)
        self.motion_tensor_offset = torch.cumsum(
            torch.tensor([0] + [m[0].size(0) for m in self.motion[:-1]]), 0
        ).to(self.device)
        self.has_translation_joint = torch.any(self.motion_joint_p_tensor > 1e-6).item()
        self.motion_weight = np.array([1.0 / len(self.motion)] * len(self.motion))

        # Object activation per frame
        motion_object_activated = []
        self.motion_contact_info = []
        for m in self.motion:
            contact = m[9]
            n_frames = m[0].size(0)
            if contact:
                object_activated = np.full((n_frames,), contact[-1][1], dtype=int)
                f0 = n_frames
                for _, obj_id, f1 in reversed(contact):
                    e = min(f1 + 80, (f1 + f0) // 2)
                    object_activated[:e] = obj_id
                    f0 = _
            else:
                object_activated = np.full((n_frames,), -1, dtype=int)
            motion_object_activated.append(object_activated)
            self.motion_contact_info.append(contact)

        self.motion_object_activated_tensor = torch.tensor(
            sum([list(_) for _ in motion_object_activated], []),
            dtype=torch.int, device=self.device,
        )

        # Sampling phases (for init_state)
        motion_phase2time_coeff, motion_phase2time_offset = [], []
        for m in self.motion:
            dt, contact = m[7], m[9]
            n_frames = m[0].size(0)
            if contact:
                n_phases = len(contact)
                phase_end = [f0 * dt for f0, _, f1 in contact]
                phase_start = [max(0, (f0 - 30)) * dt for f0, _, f1 in contact]
            else:
                n_phases = 1
                phase_end = [max(0, (n_frames - 30) * dt)]
                phase_start = [0]
            phase_start.insert(0, 0)
            phase_end.insert(0, 0)
            motion_phase2time_coeff.append([et - st for st, et in zip(phase_start, phase_end)])
            motion_phase2time_offset.append(list(phase_start))

        max_n_phases = max(len(c) for c in motion_phase2time_coeff)
        self.motion_phase2time_coeff = np.zeros((len(self.motion), max_n_phases))
        for i, t in enumerate(motion_phase2time_coeff):
            self.motion_phase2time_coeff[i, :len(t)] = t
        self.motion_phase2time_offset = np.zeros((len(self.motion), max_n_phases))
        for i, t in enumerate(motion_phase2time_offset):
            self.motion_phase2time_offset[i, :len(t)] = t

        print(f"Loaded {len(self.motion)} motion(s), total length {sum(self.motion_length):.3f}s")

    def load_motions(self, motion_file, skeleton, controllable_links, key_links):
        print(f"Loading motion: {motion_file}")
        with open(motion_file, "r") as f:
            motion_data = json.load(f)

        fps = motion_data["fps"]
        n_frames = len(motion_data["frames"])

        r, t = [], []
        contact = []
        grasp = False
        for fid, frame in enumerate(motion_data["frames"]):
            if "contact" in frame and frame["contact"]:
                obj_id = skeleton.nodes.index(frame["contact"])
                if grasp and obj_id != contact[-1][-1]:
                    contact[-1].append(fid)
                    grasp = False
                if not grasp:
                    contact.append([fid, obj_id])
                grasp = True
                if fid == n_frames - 1:
                    contact[-1].append(fid + 1)
            else:
                if grasp:
                    contact[-1].append(fid)
                grasp = False

            r.append([])
            t.append([])
            for joint in skeleton.nodes:
                if joint in frame:
                    q = frame[joint]
                    if len(q) == 2:
                        p, q = q[0], q[1]
                        if len(p) == 4 and len(q) == 3:
                            p, q = q, p
                    elif len(q) == 3:
                        p, q = q, [0.0, 0.0, 0.0, 1.0]
                    elif len(q) == 4:
                        p = [0.0, 0.0, 0.0]
                    else:
                        raise ValueError(f"Unexpected joint data length: {len(q)}")
                else:
                    q = [0.0, 0.0, 0.0, 1.0]
                    p = [0.0, 0.0, 0.0]
                r[-1].append(q)
                t[-1].append(p)

        r = torch.from_numpy(np.array(r))
        t = torch.from_numpy(np.array(t))
        motion = compute_motion(fps, skeleton, r, t)
        dt = 1.0 / fps

        # Adjust contact start times
        for i in range(len(contact)):
            contact[i][0] -= 14

        self.motion.append((
            motion.pos[:, key_links],
            motion.orient[:, key_links],
            motion.lin_vel[:, key_links],
            motion.ang_vel[:, key_links],
            motion.local_q[:, controllable_links],
            motion.local_p[:, controllable_links],
            motion.local_vel[:, controllable_links],
            dt, None, contact,
        ))
        print(f"  {n_frames} frames, {fps} Hz, {dt * (n_frames - 1):.4f}s, contact phases: {contact}")

    def sample(self, phase_id):
        """Sample initial (motion_id, motion_time) pairs for given phase IDs."""
        n = len(phase_id)
        motion_ids = np.random.choice(len(self.motion), size=n, p=self.motion_weight, replace=True)
        phase = np.random.uniform(low=0.0, high=1.0, size=n)
        motion_time = (
            phase * self.motion_phase2time_coeff[(motion_ids, phase_id)]
            + self.motion_phase2time_offset[(motion_ids, phase_id)]
        )
        return motion_ids, motion_time

    @torch.no_grad()
    def state(self, motion_ids, motion_times, with_joint_tensor=True):
        """Interpolated state at given motion IDs and times.

        Returns:
            link_tensor: (N, n_links, 13) — pos(3) + orient(4) + lin_vel(3) + ang_vel(3)
            joint_tensor: (N, n_dofs, 2) — pos + vel  (if with_joint_tensor)
            OR
            activated_obj: (N,) — activated object index per frame (if not with_joint_tensor)
        """
        motion_ids_t = torch.from_numpy(motion_ids)
        motion_times_t = torch.from_numpy(motion_times).to(device=self.device, dtype=torch.float)
        n_frames = self.motion_n_frames_tensor[motion_ids_t]
        motion_len = self.motion_length_tensor[motion_ids_t]
        dt = self.motion_dt_tensor[motion_ids_t]
        motion_id_offset = self.motion_tensor_offset[motion_ids_t]

        fid0 = (motion_times_t / motion_len).clip_(min=0, max=1).mul_(n_frames).to(torch.long)
        fid1 = (fid0 + 1).clip_(max=n_frames)
        frac = (motion_times_t - fid0 * dt).div_(dt).clip_(max=1).view(-1, 1, 1)

        fid0.add_(motion_id_offset)
        fid1.add_(motion_id_offset)

        link_pos0 = self.motion_link_pos_tensor[fid0]
        link_pos1 = self.motion_link_pos_tensor[fid1]
        link_orient0 = self.motion_link_orient_tensor[fid0]
        link_orient1 = self.motion_link_orient_tensor[fid1]
        link_vel = self.motion_link_vel_tensor[fid0]

        one_frac = 1.0 - frac
        link_pos = link_pos0.mul_(one_frac).add_(frac * link_pos1)
        link_orient = slerp(link_orient0, link_orient1, frac)
        link_tensor = torch.cat((link_pos, link_orient, link_vel), -1)

        if with_joint_tensor:
            joint_q0 = self.motion_joint_q_tensor[fid0]
            joint_q1 = self.motion_joint_q_tensor[fid1]
            joint_vel = self.motion_joint_vel_tensor[fid1]

            joint_q = slerp(joint_q0, joint_q1, frac)
            if self.has_translation_joint:
                joint_p0 = self.motion_joint_p_tensor[fid0]
                joint_p1 = self.motion_joint_p_tensor[fid1]
                joint_p = joint_p0.mul_(one_frac).add_(frac * joint_p1)
                joint_pos = (quat2expmap(joint_q) + joint_p).view(joint_q.size(0), -1)[:, self.dofs]
            else:
                joint_pos = quat2expmap(joint_q).view(joint_q.size(0), -1)[:, self.dofs]
            joint_vel = joint_vel.view(joint_q.size(0), -1)[:, self.dofs]
            joint_tensor = torch.stack((joint_pos, joint_vel), -1)
            return link_tensor, joint_tensor
        else:
            return link_tensor, self.motion_object_activated_tensor[fid0]
