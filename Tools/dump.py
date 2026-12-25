"""Step 2 of the port plan: NVIDIA's code on the CPU, one clip at a time, with every stage kept.  dump.py -> ref/<clip>.safetensors
38 saved runs (14 films x 2 lenses, 10 real clips) from their saved inputs, then three made from them: 'long' = the ten real clips one after the other (1500 frames, all with the first one's lens), 'two' and 'one' frame(s).
f64_*: everything after the network once more in 64-bit floats, by NVIDIA's own functions, to see how much of a difference is NVIDIA's own rounding. nudge: NVIDIA's 32-bit foot step again with its input moved by one part in ten million."""
import os, sys, torch, numpy as np; from pathlib import Path; from safetensors.torch import save_file
T = Path(os.environ['GEMX_TRIAL']); S = T / 'step2'; torch.set_grad_enabled(False); torch.manual_seed(0)
from gem.inference.body_video import load_body_video_config
from gem.inference.motion import load_predictor
from gem.motion.postprocess.api import SomaContactPostprocessor, PostprocessBody
from gem.motion.postprocess import contact as C
from gem.motion.frontend.time import reference_step_factors
cfg = load_body_video_config(T / 'weights/body_video_native77.yaml'); pred = load_predictor(cfg['motion']['checkpoint'], cfg['motion'], stats_path=cfg['motion']['stats'], device='cpu'); pipe = pred.pipeline.pipeline; net = pipe.denoiser3d
post = SomaContactPostprocessor(str(T / 'assets/soma'), device='cpu'); body = PostprocessBody(post.body_model); soma = body.soma
keep = {}; ONLY = sys.argv[1:]; forward32 = C._soma_forward
from gem.motion.codec.world import rollout_world
net.register_forward_pre_hook(lambda m, a, k: keep.update({'in_' + n: v for n, v in k.items() if torch.is_tensor(v)}), with_kwargs=True)
net.register_forward_hook(lambda m, a, o: keep.update({k: v.clone() for k, v in o.items()}))
net.denoiser.register_forward_pre_hook(lambda m, a: keep.update(condition=a[0].clone()))
dec = pipe.endecoder.decode; pipe.endecoder.decode = lambda x: (lambda d: (keep.update({'dec_' + k: v.clone() for k, v in d.items()}), d)[1])(dec(x))
bs = soma.batched_skinning
class F64:       # the same chain, from the same 32-bit parameters, in 64 bits
    parents = body.parents; soma = soma
    def __init__(s, off, orient, orientT): s.off, s.o, s.oT = off.double(), orient.double(), orientT.double()
    def __call__(s, *, body_pose, global_orient, transl, return_joints_only=True, **kw):
        from gem.common.geometry.rotations import axis_angle_to_matrix as X
        n = body_pose.shape[1]; L = X(torch.cat([global_orient[0][:, None], body_pose[0].reshape(n, 76, 3)], 1).double()); L = s.oT[None] @ L @ s.o[None]; W = torch.eye(4, dtype=torch.float64).repeat(1, n, 78, 1, 1)
        for j, p in enumerate(s.parents):
            t = transl[0].double() if p < 0 else (W[0, :, p + 1, :3, 3] + (W[0, :, p + 1, :3, :3] @ s.off[j]))
            W[0, :, j + 1, :3, :3] = L[:, j] if p < 0 else W[0, :, p + 1, :3, :3] @ L[:, j]; W[0, :, j + 1, :3, 3] = t
        return {'joints': W[:, :, 1:, :3, 3].clone(), 'transforms': W}
def run(name, c, saved=None):
    keep.clear(); o = pred.run(c); n = int(c['length'][0]); w, i, lg = o['pred_soma_params_global'], o['pred_soma_params_incam'], o['static_conf_logits']; out = {k: v for k, v in keep.items()}
    out |= {k: c[k] for k in ('f_imgseq', 'kp2d_native77', 'bbx_xys', 'K_fullimg', 'cam_angvel', 'frame_times')}
    out |= {'w_' + k: v for k, v in w.items()} | {'c_' + k: v for k, v in i.items()}
    f = body(**w, return_joints_only=True); out |= {'joints': f['joints'], 'transforms': f['transforms']}; out['incam_joints'] = body(**i, return_joints_only=True)['joints']; z = {**w, **{k: torch.zeros_like(w[k]) for k in ('global_orient', 'body_pose', 'transl')}}; q = body(**z, return_joints_only=True); out |= {'rest_joints': q['joints'][:, :1], 'rest_transforms': q['transforms'][:, :1]}
    # the skeleton of this build: bone offsets before and after the bone scales
    bsc = soma._pose_batch_bone_scales(n, bs.local_translations.dtype, bs.local_translations.device); off0 = bs.source_local_translations; off = soma._apply_public_bone_scales(bsc, off0); out |= {'offsets_unscaled': off0[:1], 'offsets': off[:1], 'scales60': bsc[:1]}
    if n > 1:
        p = post(i, w, lg); g = p['pred_soma_params_global']; out |= {'post_body_pose': g['body_pose'], 'post_transl': g['transl']}; f = body(**g, return_joints_only=True); out |= {'post_joints': f['joints'], 'post_transforms': f['transforms']}
        from soma.geometry.rig_utils import precompute_joint_orient
        o_, oT = precompute_joint_orient(soma._default_reference_pose_(), soma.output_joint_parent_ids) if hasattr(soma, '_default_reference_pose_') else precompute_joint_orient(soma.get_reference_pose(**soma._default_reference_pose) if isinstance(soma._default_reference_pose, dict) else soma._default_reference_pose, soma.output_joint_parent_ids)
        m = F64(off[0, 1:], o_[1:], oT[1:]); d = dec(keep['pred_x'].double()); ro = rollout_world(d['global_orient_gv'], d['local_transl_vel'], d['global_orient'], c['cam_angvel'].double()); w = {**w, 'body_pose': d['body_pose'], **ro}
        a = m(body_pose=w['body_pose'], global_orient=w['global_orient'], transl=w['transl']); out |= {'f64_joints': a['joints'], 'f64_transforms': a['transforms'], 'f64_transl': w['transl']}; C._soma_forward = lambda f, p: f(**p); w2 = {**w, 'transl': C.correct_static_translation(w, lg, m)}; bp = C.correct_static_pose(w2, lg, m); b = m(body_pose=bp, global_orient=w['global_orient'], transl=w2['transl']); out |= {'f64_post_joints': b['joints'], 'f64_post_transforms': b['transforms']}; C._soma_forward = forward32; w = o['pred_soma_params_global']
        near = lambda v: v * (1 + 1e-7 * torch.sign(torch.randn_like(v))); g2 = post(i, {**w, 'body_pose': near(w['body_pose']), 'transl': near(w['transl']), 'global_orient': near(w['global_orient'])}, lg)['pred_soma_params_global']; nudge = 1000 * float((body(**g2, return_joints_only=True)['joints'] - out['post_joints']).norm(dim=-1).max())
    say = ''
    if saved is not None:
        r = saved['raw_predictions']['pred_soma_params_global']; say = ' '.join(f'{k} {float((w[k] - r[k]).abs().max()):.1e}' for k in ('body_pose', 'transl')) + f" | post {float((out['post_body_pose'] - saved['pred_soma_params_global']['body_pose']).abs().max()):.1e} {float((out['post_transl'] - saved['pred_soma_params_global']['transl']).abs().max()):.1e}"
    if n > 1: say += f" | NVIDIA's 32 against 64 bits, mm: before {1000 * float((out['joints'] - out['f64_joints']).norm(dim=-1).max()):.4f}, after {1000 * float((out['post_joints'] - out['f64_post_joints']).norm(dim=-1).max()):.4f}; NVIDIA's 32 bits nudged by 1e-7: {nudge:.4f}"
    say += f" | clock whole {bool((keep['in_positions'] == torch.arange(n)).all())}"
    save_file({k: v.contiguous().clone() for k, v in out.items()}, S / 'ref' / f'{name}.safetensors'); print(f'{name:20} {n:5} {say}', flush=True)
runs = [(f'{p.stem}', p) for d in ('out', 'out2') for p in sorted((T / d).glob('*.pt'))] + [(p.stem, p) for p in sorted((T / 'real/gem').glob('*.pt'))]; real = []
for n, p in runs:
    s = torch.load(p, weights_only=False, map_location='cpu'); ONLY and n not in ONLY or run(n, s['conditions'], s); real += [s['conditions']] if n[1:3].isdigit() else []
keys = ('f_imgseq', 'kp2d_native77', 'bbx_xys', 'K_fullimg', 'cam_angvel'); N = sum(int(c['length'][0]) for c in real); j = {**real[0], **{k: torch.cat([c[k] for c in real], 1) for k in keys}, 'length': torch.tensor([N]), 'frame_times': (torch.arange(N, dtype=torch.float64) / 30)[None]}; j['K_fullimg'] = real[0]['K_fullimg'][:, :1].expand(1, N, 3, 3).clone(); run('long', j)
for n, k in (('two', 2), ('one', 1)): run(n, {**real[0], **{x: real[0][x][:, :k] for x in keys}, 'length': torch.tensor([k]), 'frame_times': real[0]['frame_times'][:, :k]})
if ONLY: sys.exit()
# what is the same for everybody
pt = soma.procedural_transforms; ref = soma._default_reference_pose; ref = soma.get_reference_pose(**ref) if isinstance(ref, dict) else ref; st = soma.xlo_skeleton_transfer
save_file({'parents': torch.tensor(body.parents), 'reference_orient': ref[..., :3, :3].contiguous().clone(), 'source_joint_orient': pt.source_joint_orient.contiguous().clone(), 'source_joint_orient_parent_t': pt.source_joint_orient_parent_t.contiguous().clone(), 'stats_mean': pipe.endecoder.mean.clone(), 'stats_std': pipe.endecoder.std.clone(), 'stats_raw_std': pipe.endecoder.raw_std.clone()}, S / 'ref' / 'fixed.safetensors')
print('names', list(soma.public_joint_names)); print('scale names', soma.scale_param_names); print('checkpoint codec buffers', [k for k in torch.load(cfg['motion']['checkpoint'], map_location='cpu', weights_only=False, mmap=True)['state_dict'] if 'endecoder' in k])

# builds nobody in the clips has: body numbers and bone lengths drawn at random, up to about three standard deviations
g = torch.Generator().manual_seed(7); B = 200; idn = torch.randn(B, 128, generator=g) * torch.linspace(.3, 1.5, B)[:, None]; sc = torch.cat([torch.ones(B, 1), torch.exp(torch.randn(B, 56, generator=g) * .15)], 1); off = []
for b in range(B):
    post.body_model(global_orient=torch.zeros(1, 1, 3), body_pose=torch.zeros(1, 1, 228), identity_coeffs=idn[b][None, None], scale_params=sc[b][None, None], transl=torch.zeros(1, 1, 3), return_joints_only=True); q = soma._pose_batch_bone_scales(1, torch.float32, 'cpu'); off.append(soma._apply_public_bone_scales(q, bs.source_local_translations)[0])
save_file({'identity': idn, 'scales': sc, 'offsets': torch.stack(off)}, S / 'ref' / 'builds.safetensors'); print('builds', B)
