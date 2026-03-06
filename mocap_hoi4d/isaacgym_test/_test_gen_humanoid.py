"""Test generating humanoid.xml from SMPLX betas using SMPL_Robot."""
import sys
import types

# Create a stub smpl_sim package to bypass heavy envs imports
smpl_sim_stub = types.ModuleType('smpl_sim')
smpl_sim_stub.__path__ = ['/home/featurize/work/Projects/SMPLSim/smpl_sim']
smpl_sim_stub.__package__ = 'smpl_sim'
smpl_sim_stub.__file__ = '/home/featurize/work/Projects/SMPLSim/smpl_sim/__init__.py'
sys.modules['smpl_sim'] = smpl_sim_stub
sys.modules['smpl_sim.envs'] = types.ModuleType('smpl_sim.envs')
sys.path.insert(0, '/home/featurize/work/Projects/SMPLSim')

import torch
import numpy as np
from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot

# Load betas from the data
d = np.load('/home/featurize/work/Projects/mocap-hoi4d/outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz')
betas = torch.tensor(d['betas'][:1], dtype=torch.float32)
print(f'Input betas shape: {betas.shape}, values: {betas[0, :6].numpy()}')

robot_cfg = {
    'mesh': False,
    'rel_joint_lm': False,
    'upright_start': False,
    'remove_toe': False,
    'real_weight': True,
    'real_weight_porpotion_capsules': True,
    'real_weight_porpotion_boxes': True,
    'replace_feet': True,
    'big_ankle': True,
    'freeze_hand': False,
    'box_body': True,
    'body_params': {},
    'joint_params': {},
    'geom_params': {},
    'actuator_params': {},
    'model': 'smplx',
    'ball_joint': False,
    'create_vel_sensors': False,
    'sim': 'isaacgym',
}

smpl_robot = SMPL_Robot(robot_cfg, data_dir='/home/featurize/work/assets/smpl-models/smplx')

# Generate with actual betas
smpl_robot.load_from_skeleton(betas=betas, gender=[0])
print(f'Height with input betas: {smpl_robot.height}')
smpl_robot.write_xml('/tmp/test_humanoid_custom.xml')
print('Wrote /tmp/test_humanoid_custom.xml')

# Generate with zero betas for comparison
smpl_robot.load_from_skeleton(betas=torch.zeros(1, 10), gender=[0])
print(f'Height with zero betas: {smpl_robot.height}')
smpl_robot.write_xml('/tmp/test_humanoid_zero.xml')
print('Wrote /tmp/test_humanoid_zero.xml')
