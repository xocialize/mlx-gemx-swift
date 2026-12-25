"""What step 4's parts are compared with, by step 1's own functions (read out of run_variants.py, not copied).  -> GEM-X-trial/step4
  cutouts.safetensors   eight frames as Python read them, four squares each, and both cut-outs by plain sampling
  follow/<film>         the points step 1 followed by and the squares it made from them, the frame it began in and the box it saw there
  boxes/<film>.f32      the squares of NVIDIA's own detector, for gemx --boxes"""
import ast, json, os; from pathlib import Path; import numpy as np, torch; from safetensors.numpy import save_file, load_file
T = Path(os.environ['GEMX_TRIAL']); S = T / 'step4'; (S / 'follow').mkdir(parents=True, exist_ok=True); (S / 'boxes').mkdir(exist_ok=True)
MEAN, STD = (np.array(v, np.float32) for v in ([.485, .456, .406], [.229, .224, .225])); src = (T / 'step1/run_variants.py').read_text()
for f in ast.parse(src).body:
    if isinstance(f, ast.FunctionDef) and f.name in ('bilinear', 'crop77_plain', 'crop_plain'): exec(ast.get_source_segment(src, f))
out = {}
for p in sorted((T / 'step1/references').glob('*.safetensors')):
    r = load_file(p); f = r['frame']; b = r['box'].reshape(3); H, W = f.shape[:2]
    B = np.stack([b, [0, 0, b[2] * .8], [W, H, b[2]], [W / 2 + .3, H / 2 - .7, 150]]).astype(np.float32); k = p.stem
    out[k + '.frame'] = np.ascontiguousarray(f); out[k + '.boxes'] = B; out[k + '.points'] = np.ascontiguousarray(crop77_plain([f] * 4, B).numpy()); out[k + '.pose'] = np.stack([crop_plain(f, x).numpy() for x in B])
save_file(out, S / 'cutouts.safetensors'); vis = json.loads((T / 'step1/vision.json').read_text())
for p in sorted((T / 'step1/gpu/follow').glob('*.pt')):
    c = torch.load(p, weights_only=False, map_location='cpu')['conditions']; n = p.stem; N = c['bbx_xys'].shape[1]; big = [max(b, key=lambda r: (r[2] - r[0]) * (r[3] - r[1])) if b else None for _, b in vis[n]['rows']][:N]; a = [0 if b is None else (b[2] - b[0]) * (b[3] - b[1]) for b in big]; s = int(np.argmax(a))
    save_file({'points': c['kp2d_native77'][0].numpy(), 'boxes': c['bbx_xys'][0].numpy(), 'start': np.array([s], np.int32), 'box': np.array(big[s][:4], np.float64), 'K': c['K_fullimg'][0, 0].numpy(), 'features': c['f_imgseq'][0].numpy()}, S / f'follow/{n}.safetensors')
    old = next(q for q in (T / f'out/{n}.fov35.pt', T / f'out2/{n}.fov35.pt', T / f'real/gem/{n}.default.pt') if q.exists()); torch.load(old, weights_only=False, map_location='cpu')['conditions']['bbx_xys'][0].numpy().astype(np.float32).tofile(S / f'boxes/{n}.f32')
print(len(out) // 4, 'frames,', len(list((S / 'follow').glob('*'))), 'films')
