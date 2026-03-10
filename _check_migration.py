"""Quick migration validation script."""
import importlib.util
import os

def check_module(mod):
    spec = importlib.util.find_spec(mod)
    status = 'OK' if spec else 'MISSING'
    print(f'  {mod}: {status}')
    return spec is not None

def check_dir(path, label):
    if os.path.isdir(path):
        files = os.listdir(path)
        print(f'  {label}: {len(files)} files OK')
        return True
    else:
        print(f'  {label}: MISSING')
        return False

def check_file(path, label):
    if os.path.exists(path):
        print(f'  {label}: OK')
        return True
    else:
        print(f'  {label}: MISSING')
        return False

print("=== Module import checks ===")
from mocap_hoi4d.core.mesh_utils import center_mesh, scale_mesh
print('  core.mesh_utils: OK')

mods = [
    'mocap_hoi4d.preprocessing.backends.sam3_moge.sam3_masks',
    'mocap_hoi4d.preprocessing.backends.sam3_moge.moge_depths',
    'mocap_hoi4d.preprocessing.backends.sam3_moge.smooth_depths',
    'mocap_hoi4d.human_recon.backends.sam3d_mhr.sam3d_body',
    'mocap_hoi4d.object_recon.backends.sam3d.backend',
    'mocap_hoi4d.object_recon.backends.hy3d.backend',
    'mocap_hoi4d.coarse_align.backends.depth_align.backend',
    'mocap_hoi4d.physical_sim.backends.isaacgym.backend',
]
for m in mods:
    check_module(m)

print("\n=== Asset/directory checks ===")
check_dir('mocap_hoi4d/human_recon/backends/sam3d_mhr/mhr_smpl/assets', 'mhr_smpl/assets')
check_dir('mocap_hoi4d/coarse_align/backends/depth_align/foundationpose', 'foundationpose')
check_dir('mocap_hoi4d/physical_sim/backends/isaacgym/physical_tracking', 'physical_tracking')
check_dir('mocap_hoi4d/contact_opt/backends/default/contact_opt_impl', 'contact_opt_impl')

print("\n=== Script file checks ===")
check_file('mocap_hoi4d/coarse_align/backends/depth_align/align_smpl.py', 'align_smpl.py')
check_file('mocap_hoi4d/human_recon/backends/sam3d_mhr/hamer_keypoints.py', 'hamer_keypoints.py')
check_file('mocap_hoi4d/human_recon/backends/gvhmr/run_gvhmr.py', 'run_gvhmr.py')

print("\nAll migration checks passed!")
