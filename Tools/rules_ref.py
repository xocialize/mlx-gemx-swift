"""Step 1's rules on NVIDIA's results as dumped (the raw ones, before the foot step), by step 1's own code.  -> rules/<clip>.safetensors"""
import os, sys; from pathlib import Path; T = Path(os.environ['GEMX_TRIAL']); S = T / 'step2'; sys.path.insert(0, str(T / 'step1'))
from base import *; from filters import *; from rules import paths; from floor import settle; from pnp import stand, camR; from safetensors.numpy import load_file, save_file
from scipy.spatial.transform import Rotation as Rot
class Ref(Film):
    def __init__(s, p):
        r = load_file(p); w = r['transforms'][0, :, 1:, :3, :3].astype(np.float64); q = r['rest_transforms'][0, 0, 1:, :3, :3].astype(np.float64); J0 = r['rest_joints'][0, 0].astype(np.float64); s.name = p.stem; s.n = len(w); s.tpose = J0 - J0[0]; s.contact = 1 / (1 + np.exp(-r['static_conf_logits'][0].astype(np.float32))); s.kp = r['kp2d_native77'][0]; s.K = r['K_fullimg'][0, 0]; s.incam = r['incam_joints'][0, :, 0].astype(np.float64)
        s.camturn = (rot(Rot.from_rotvec(r['w_global_orient'][0]).as_matrix()) * rot(Rot.from_rotvec(r['c_global_orient'][0]).as_matrix()).inv()).as_matrix(); wo = r['joints'][0, :, 0].astype(np.float64); see = s.camturn[:, :, 2]; s.down = np.degrees(np.arcsin(-see[:, 1])); m = float(np.median(np.unwrap(np.arctan2(see[:, 0], see[:, 2])))); s.turn = Rot.from_euler('y', np.pi - m); s.G = s.turn.as_matrix() @ (w @ np.swapaxes(q, 1, 2)); s.world = s.turn.apply(wo - wo[0])
(S / 'rules').mkdir(exist_ok=True); far = []
for p in sorted((S / 'ref').glob('*.safetensors')):
    if p.stem in ('fixed', 'builds', 'one', 'two'): continue
    f = Ref(p); G = world(turns(local(f.G), gauss(1.0))); P, gap = paths(f, G); q, low = settle(f, G, P['ray'], sigma=8); est = float(np.median(f.down)); st, miss = stand(f, G, est); far += [p.stem] if gap >= 10 else []
    save_file({'G': np.ascontiguousarray(G), 'hips': np.ascontiguousarray(q - [q[0, 0], 0, q[0, 2]]), 'way': np.ascontiguousarray(P['ray']), 'stand': st, 'low': low, 'gap_tilt': np.array([gap, est]), 'tpose': f.tpose}, S / 'rules' / f'{p.stem}.safetensors')
print('rules saved for', len(list((S / 'rules').glob('*'))), 'clips; distance from the 2D points in', far)
for n in SET1 + SET2:       # the same as step 1 kept?
    a = Film(n); G = world(turns(local(a.G), gauss(1.0))); P, _ = paths(a, G); q, _ = settle(a, G, P['ray'], sigma=8); b = load_file(S / 'rules' / f'{n}.fov35.safetensors')['hips']; d = np.abs(q - [q[0, 0], 0, q[0, 2]] - b).max()
    if d > 1e-6: print(n, 'differs from step 1 by', d)
