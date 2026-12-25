"""Where NVIDIA's 32-bit result leaves its 64-bit one with a still camera."""
import os, sys, torch; from safetensors.torch import load_file; torch.set_grad_enabled(False)
from gem.common.geometry.rotations import *; import torch.nn.functional as F
import gem.motion.codec.world as W
for n in sys.argv[1:]:
    r = load_file(f"{os.environ['GEMX_TRIAL']}/step2/ref/{n}.safetensors"); gv, c, cam, v = r['dec_global_orient_gv'], r['dec_global_orient'], r['cam_angvel'], r['dec_local_transl_vel']; still = bool((cam == torch.tensor([1., 0, 0, 0, 1, 0])).all())
    seen = {}; gs = W.gaussian_smooth; W.gaussian_smooth = lambda x, **k: (seen.update(turn=x.clone()), gs(x, **k))[1]
    a = W.rollout_world(gv.clone(), v, c, cam); ta = seen['turn']; b = W.rollout_world(gv.double(), v.double(), c.double(), cam.double()); tb = seen['turn']
    old = torch.linalg.cross; zero = lambda x, **k: gs(torch.zeros_like(x), **k); W.gaussian_smooth = zero; z = W.rollout_world(gv.clone(), v, c, cam); W.gaussian_smooth = gs
    h = lambda p, q: float((matrix_to_axis_angle(axis_angle_to_matrix(p['global_orient'].double()) @ axis_angle_to_matrix(q['global_orient'].double()).mT)).norm(dim=-1).max()) * 57.29578; d = lambda p, q: 1000 * float((p['transl'].double() - q['transl'].double()).norm(dim=-1).max())
    print(f"{n:14} still camera {still}; frames given a turn of the camera that isn't there: {int((ta.norm(dim=-1) > 0).sum())} of {ta.shape[1]}, {float(ta.norm(dim=-1).max()) * 57.3:.4f} deg each (64 bits: {float(tb.norm(dim=-1).max()) * 57.3:.1e}); 32 against 64: {h(a, b):.4f} deg, {d(a, b):.3f} mm" + (f"; 32 with those turns set to zero against 64: {h(z, b):.5f} deg, {d(z, b):.4f} mm" if still else ''))
