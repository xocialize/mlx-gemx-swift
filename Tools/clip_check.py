"""Step 5's gate: Swift's .vrma against the Python converter's, made from the same numbers.
    gemx-smoke clip NUMBERS SWIFT            then   python clip_check.py NUMBERS SWIFT PYTHON
NUMBERS holds gemx's .safetensors; Python's clips are written to PYTHON. The files are read by verify_vrma.py's reader, which shares nothing with either
writer, and played here with matrices. (VRM Animation's schemas and three-vrm: clip_three.mjs.) Prints, for each clip, the worst over all bones and frames. Exit 1 if a limit is missed."""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
KIMODO = Path(os.environ.get('KIMODO_TO_VRMA', 'kimodo-to-vrma')); sys.path.insert(0, str(KIMODO))
import numpy as np, kimodo_to_vrma as kv, verify_vrma as vv
from scipy.spatial.transform import Rotation
from safetensors.numpy import load_file
SIX = ['leftFoot', 'leftToes', 'rightFoot', 'rightToes', 'leftHand', 'rightHand']

def played(path):
    a = vv.Animation(path); up = {b: a.glb.nodes[i] for b, i in a.bone_node.items()}; turn, place = {}, {}
    for b in [b for b in vv.VRM_PARENT if b in a.bone_node]:
        p = vv.VRM_PARENT[b]
        if p is None: turn[b], place[b] = a.rotation[b], a.translation
        else: turn[b] = turn[p] @ a.rotation[b]; place[b] = place[p] + turn[p] @ np.array(up[b]['translation'])
    return a, turn, place

def one(job):
    src, swift, python = job; n = src.stem; r = load_file(src); T, H, P = r['turns'], r['hips'], r['tpose']
    q = Rotation.from_matrix(T.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(len(T), 77, 4)
    kv.write_vrma(python / f'{n}.vrma', kv.retarget(q, H, P, fingers=False), np.arange(len(T)) / 30.0, n, {})
    a, ta, pa = played(swift / f'{n}.vrma'); b, tb, pb = played(python / f'{n}.vrma'); bones = list(ta)
    own = r['places'] - H[0] * [1, 0, 1] if 'places' in r else None; J = {b: vv.J[s] for b, s in kv.BONE_MAP.items()}
    c = json.loads((swift / f'{n}.contacts.json').read_text()); keyed = a.number_checks()
    return dict(name=n, frames=len(T), same=sorted(ta) == sorted(tb), bones=len(bones), problems=a.problems, flips=keyed['quat_sign_flips'], bad=keyed['nan_or_inf'],
        extra=[x for x in a.bone_node if any(w in x for w in ('Thumb', 'Index', 'Middle', 'Ring', 'Little', 'Eye', 'jaw'))],
        place=max(1000 * np.linalg.norm(pa[x] - pb[x], axis=-1).max() for x in bones), turn=max(vv.rotation_angle(np.swapaxes(ta[x], -1, -2) @ tb[x]).max() for x in bones),
        own=max(1000 * np.linalg.norm(pa[x] - own[:, J[x]], axis=-1).max() for x in bones if x != 'head'), head=1000 * np.linalg.norm(pa['head'] - own[:, J['head']], axis=-1), pyhead=1000 * np.linalg.norm(pb['head'] - own[:, J['head']], axis=-1).max(),
        half=int((vv.rotation_angle(np.concatenate([a.rotation[x] for x in bones])) > 179).sum() + (vv.rotation_angle(T.reshape(-1, 3, 3)) > 179.9).sum()),
        contacts=float(np.abs(np.array(c['still']) - 1 / (1 + np.exp(-r['contacts']))).max()) if c['bones'] == SIX and c['frames'] == len(T) else 9.0, times=float(np.abs(a.times - (np.arange(len(T)) / 30).astype(np.float32)).max()))

if __name__ == '__main__':
    numbers, swift, python = map(Path, sys.argv[1:4]); python.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool: rows = list(pool.map(one, [(f, swift, python) for f in sorted(numbers.glob('*.safetensors'))]))
    failed = []
    for r in rows:
        bad = [k for k, limit in (('place', .1), ('turn', .01), ('own', .1), ('contacts', 5.1e-5), ('times', 1e-6)) if not r[k] <= limit] + [k for k in ('problems', 'extra', 'flips', 'bad') if r[k]] + ([] if r['same'] and r['bones'] == 22 else ['bones'])
        if r['head'].max() > .1: bad.append('head')
        failed += [(r['name'], b) for b in bad]
        print(f"{r['name']:12} {r['frames']:5} frames | against Python's clip {r['place']:.1e} mm {r['turn']:.1e} deg | against GEM-X's joints {r['own']:.5f} mm, head {r['head'].max():.2f} (mean {r['head'].mean():.2f}; Python's {r['pyhead']:.2f}) | near half turns {r['half']} | contacts {r['contacts']:.1e} | {'ok' if not bad else 'MISSED: ' + ', '.join(bad)} {r['problems'] or ''}")
    print(f"{len(rows)} clips, {sum(r['frames'] for r in rows)} frames: worst {max(r['place'] for r in rows):.1e} mm, {max(r['turn'] for r in rows):.1e} deg; {len(failed)} missed"); sys.exit(bool(failed))
