"""Reference results for the two image models (step 3 of AB-P-0022), from NVIDIA's code unchanged. Run with the trial's Python:
  images_ref.py taps                      every stage of one drawn and one real frame, on the CPU -> step3/taps
  images_ref.py clip points|pose DEVICE [CLIP...]   whole clips -> step3/clips (cpu: the reference) or step3/floor (mps: NVIDIA against itself)
  images_ref.py parts                     the 2D-point model layer by layer, and without its 16-bit rounding -> step3/taps
  images_ref.py flips                     how many points move on the graphics card when the cut-outs are moved by 1e-7, three tries
  images_ref.py nudge                     how far NVIDIA's encoders move when their input is moved by 1e-7
  images_ref.py variants                  the CPU against itself on the eight frames: other batch sizes, unpacked query/key/value
The six clips were fixed before any port result existed: 493 frames, 37,961 points."""
import os, sys, time; from pathlib import Path
import numpy as np, torch; from safetensors.torch import save_file, load_file
T = Path(os.environ['GEMX_TRIAL']); S = T / 'step3'; torch.set_grad_enabled(False)
from gem.common.pose2d import load_native77_detector; from gem.common.pose2d import native77 as N; from gem.common.backbones import dinov3 as D
from gem.pose.api import load_pose_checkpoint; from gem.pose.data.crop import prepare_pose_batch
from gem.inference.body_video import load_body_video_config, body_release; from gem.inference.video import VideoFrames
import transformers.models.dinov3_vit.modeling_dinov3_vit as H
CLIPS = ['getup', 'kick', 'sit', 'walk', 'pickup', 'r69']; BATCH = 4; cfg = load_body_video_config(T / 'weights/body_video_native77.yaml'); o = cfg['observations']
def source(n):
    for d, r in (('out', f'out/{n}.fov35.pt'), ('out2', f'out2/{n}.fov35.pt'), ('real/gem', f'real/gem/{n}.default.pt')):
        if (T / r).exists(): return VideoFrames(T / d / 'norm' / f'{n}.mp4'), torch.load(T / r, weights_only=False, map_location='cpu')['conditions']
def points_model(dev='cpu'): return load_native77_detector(o['checkpoint'], release_id=o['release_id'], device=dev, batch_size=BATCH).model.eval()
def pose_model(dev='cpu'): return load_pose_checkpoint(cfg['pose']['checkpoint'], body_release(cfg), device=dev)
def put(path, d): path.parent.mkdir(exist_ok=True, parents=True); save_file({k: v.detach().cpu().contiguous().clone() for k, v in d.items()}, str(path))
def tap(m, keep, name): return m.register_forward_hook(lambda _, a, r: keep.__setitem__(name, (r[0] if isinstance(r, tuple) else r).detach().float().clone()))
def both(a): a, b = a.chunk(2); return (a + N.flip_native77_heatmaps(b)) * .5

def clip(which, dev, names):
    model = (points_model if which == 'points' else pose_model)(dev); out = S / ('clips' if dev == 'cpu' else 'floor')
    for n in names:
        frames, c = source(n); box, K = c['bbx_xys'][0], c['K_fullimg'][0]; T0 = time.time(); keep = {}; h = tap(model.backbone, keep, 'f'); rows = {}
        def add(k, v): rows.setdefault(k, []).append(v.cpu())
        for s in range(0, len(box), BATCH):
            f = [np.array(frames[i]) for i in range(s, min(s + BATCH, len(box)))]; b = box[s:s + BATCH]; first = [i for i in range(len(f)) if (s + i) % 8 == 0]
            if which == 'points':
                x = N.crop_native77_inputs(f, b); m = both(model(torch.cat((x, x.flip(-1))).to(dev))); add('crop77', x); add('heatmaps', m); add('points77', N.decode_native77_heatmaps(m, b)); add('features', keep['f'][first])
            else:
                x = prepare_pose_batch(f, b, K[s:s + BATCH], crop_convention='motion_training', device=dev); r = model.encode(x); add('crop_pose', x['img']); add('pose_token', r.pose_tokens); add('features', keep['f'][first])
        h.remove(); rows = {k: torch.cat(v) for k, v in rows.items()}
        if dev != 'cpu': rows = {k: v for k, v in rows.items() if not k.startswith('crop')}
        if dev == 'cpu' and which == 'points': rows |= {k: c[k] for k in ('bbx_xys', 'K_fullimg', 'cam_angvel')} | {'saved_points77': c['kp2d_native77'], 'saved_pose_token': c['f_imgseq']}
        put(out / f'{n}.{which}.safetensors', rows); print(f'{which} {dev} {n}: {len(box)} frames, {(time.time() - T0) / len(box):.2f} s a frame', flush=True)

def taps():
    for which in ('points', 'pose'):
        model = (points_model if which == 'points' else pose_model)(); e = model.backbone.encoder; mod = D if which == 'points' else H; real = mod.apply_rotary_pos_emb
        for n in ('wave-40', 'r69-60'):
            r = load_file(str(T / f'step1/references/{n}.safetensors')); keep = {}; hs = [tap(e.embeddings, keep, 'embedded'), tap(e.norm, keep, 'normed'), tap(e.layer[0].attention, keep, 'attention0'), tap(e.layer[0].mlp, keep, 'mlp0')] + [tap(e.layer[i], keep, f'layer{i}') for i in (0, 1, 3, 7, 15, 23, 31)]
            def spy(q, k, cos, sin, **kw):
                a, b = real(q, k, cos, sin, **kw)
                if 'q0' not in keep: keep.update({'q0': q.float().clone(), 'k0': k.float().clone(), 'q0_turned': a.float().clone(), 'k0_turned': b.float().clone(), 'cos': cos.float().clone(), 'sin': sin.float().clone()})
                return a, b
            mod.apply_rotary_pos_emb = spy
            if which == 'points':
                hs += [tap(m, keep, f'head{i}') for i, m in enumerate(model.keypoint_head.deconv_layers) if not isinstance(m, torch.nn.ReLU)] + [tap(model.keypoint_head.final_layer, keep, 'maps')]
                x = r['crop77'][None]; x = torch.cat((x, x.flip(-1))); model(x); keep['input'] = x
            else:
                t = model.task.head; inner = {}; hs += [tap(t.init_to_token, keep, 'token_in'), t.transformer.register_forward_hook(lambda _, a, v: inner.__setitem__('l', [z.clone() for z in v]))]
                batch = {'img': r['crop_pose'][None], 'bbx_xys': r['box'][None], 'K_fullimg': r['K'][None]}; tap(model.conditioning, keep, 'cliff'); model.encode(batch); keep |= {f'decoder{i}': v for i, v in enumerate(inner['l'])}; keep['input'] = batch['img']; keep['box'] = r['box']; keep['K'] = r['K']
            mod.apply_rotary_pos_emb = real; [h.remove() for h in hs]; put(S / f'taps/{which}.{n}.safetensors', keep); print(which, n, {k: tuple(v.shape) for k, v in keep.items()} if n == 'wave-40' else '', flush=True)

def variants():
    import torch.nn.functional as F
    R = {p.stem: load_file(str(p)) for p in sorted((T / 'step1/references').glob('*.safetensors'))}; m = points_model(); rel = lambda a, b: float((a - b).norm() / b.norm())
    x = torch.stack([r['crop77'] for r in R.values()]); xx = torch.stack((x, x.flip(-1)), 1); ref = torch.stack([r['heatmaps_joined'] for r in R.values()]); bb = torch.stack([r['backbone77'] for r in R.values()]); box = torch.stack([r['box'] for r in R.values()])
    def show(name, f):
        feats = torch.cat(f[0]); maps = torch.cat(f[1]); p, q = N.decode_native77_heatmaps(maps, box), N.decode_native77_heatmaps(ref, box); d = (p - q)[..., :2].norm(dim=-1)
        print(f'{name}: encoder off by {max(rel(a, b) for a, b in zip(feats, bb.flatten(0, 1))):.1e} at most, heatmaps by {float((maps - ref).abs().max()):.1e}; points over 0.1 px: {int((d > .1).sum())} of {d.numel()}, sure ones {int(((d > .1) & (q[..., 2] > .5)).sum())}', flush=True)
    def run(size, order=None):
        f, g = [], []
        for s in range(0, 8, size):
            keep = {}; h = tap(m.backbone, keep, 'f'); y = xx[s:s + size].transpose(0, 1).flatten(0, 1); g.append(both(m(y))); f.append(keep['f'].unflatten(0, (2, -1)).transpose(0, 1).flatten(0, 1)); h.remove()
        return f, g
    show('the same again, 2 pictures at a time', run(1)); show('8 pictures at a time', run(4)); show('16 at a time', run(8))
    packed = D.F; 
    class Apart:  # three projections in place of the packed one
        def __getattr__(self, k): return getattr(F, k)
        def linear(self, h, w, b): return torch.cat([F.linear(h, a.contiguous().clone(), c.contiguous().clone()) for a, c in zip(w.chunk(3), b.chunk(3))], -1)
    D.F = Apart(); show('three projections, 2 at a time', run(1)); D.F = packed
    p = pose_model(); K = torch.stack([r['K'] for r in R.values()]); z = {'img': torch.stack([r['crop_pose'] for r in R.values()]), 'bbx_xys': box, 'K_fullimg': K}; keep = {}; tap(p.backbone, keep, 'f'); tok = p.encode(z).pose_tokens
    print(f"pose model, 8 at a time: encoder {max(rel(a, r['backbone_pose']) for a, r in zip(keep['f'], R.values())):.1e}, token {max(rel(a.flatten(), r['pose_token'].flatten()) for a, r in zip(tok, R.values())):.1e}")

def parts():
    """For checking the 2D-point model a piece at a time: what each of its 32 layers was given and gave, and the same weights run whole without the 16-bit rounding."""
    m = points_model(); e = m.backbone.encoder; R = {n: load_file(str(T / f'step1/references/{n}.safetensors')) for n in ('wave-40', 'r69-60')}; both_ways = lambda x: torch.cat((x[None], x[None].flip(-1)))
    for n, r in R.items():
        keep = {}; hs = [tap(e.embeddings, keep, 'layer-1'), tap(e.norm, keep, 'normed')] + [tap(l, keep, f'layer{i}') for i, l in enumerate(e.layer)]; keep['maps'] = m(both_ways(r['crop77'])); [h.remove() for h in hs]; R[n] = r, keep
    state = torch.load(o['checkpoint'], map_location='cpu', weights_only=True, mmap=True)['state_dict']; state = {k: v.float() if k.endswith('periods') else v for k, v in state.items()}
    c = D.dinov3_vith16plus_config(); c.layer_norm_eps = 1e-6; c.pos_embed_rescale = None
    with torch.device('meta'): p = D.DinoV3Backbone(config=c)
    p.encoder.load_state_dict(D.convert_dinov3_native_state_dict(state, prefix='backbone.'), strict=True, assign=True); p.eval()
    for n, (r, keep) in R.items(): keep['plain'] = p(both_ways(r['crop77'])); put(S / f'taps/parts.{n}.safetensors', keep); print('parts', n, 'without the rounding the encoder gives something', f"{float((keep['plain'].flatten(2).transpose(1, 2) - keep['normed'][:, 5:]).norm() / keep['normed'][:, 5:].norm()):.1e}", 'away', flush=True)

def nudge():
    """How far each encoder's output moves when its input moves by one part in ten million."""
    R = [load_file(str(p)) for p in sorted((T / 'step1/references').glob('*.safetensors'))]; g = torch.Generator().manual_seed(0); rel = lambda a, b: max(float((x - y).norm() / y.norm()) for x, y in zip(a, b))
    for which, key in (('points', 'crop77'), ('pose', 'crop_pose')):
        m = (points_model if which == 'points' else pose_model)(); x = torch.stack([r[key] for r in R]); a = m.backbone(x); off = []
        for _ in range(3): off.append(rel(m.backbone(x * (1 + 1e-7 * torch.randn(x.shape, generator=g))), a))
        print(f'{which} encoder, input moved by 1e-7 of itself, three tries: ' + ', '.join(f'{v:.1e}' for v in off), flush=True)

def flips():
    """How many sure points move on the graphics card, against the CPU, when the cut-outs are moved by 1e-7 of themselves: NVIDIA's scatter, three times over."""
    m = points_model('mps'); R = {n: load_file(str(S / f'clips/{n}.points.safetensors')) for n in CLIPS}
    for seed in (1, 2, 3):
        g = torch.Generator().manual_seed(seed); moved = sure = 0; per = {}
        for n, r in R.items():
            x, box, ref = r['crop77'], r['bbx_xys'][0], r['points77']; x = x * (1 + 1e-7 * torch.randn(x.shape, generator=g)); p = torch.cat([N.decode_native77_heatmaps(both(m(torch.cat((y, y.flip(-1))).to('mps'))), b) for y, b in zip(x.split(BATCH), box.split(BATCH))])
            d = ((p - ref)[..., :2].norm(dim=-1) > .1) & (ref[..., 2] > .5); per[n] = int(d.sum()); put(S / f'tries/{n}.{seed}.safetensors', {'points77': p}); moved += per[n]; sure += int((ref[..., 2] > .5).sum())
        print(f'try {seed}: {moved} of {sure} sure points moved', per, flush=True)

a = sys.argv[1:]
if a[0] == 'taps': taps()
elif a[0] == 'variants': variants()
elif a[0] == 'nudge': nudge()
elif a[0] == 'parts': parts()
elif a[0] == 'flips': flips()
else: clip(a[1], a[2], a[3:] or CLIPS)
