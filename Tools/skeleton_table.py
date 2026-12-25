"""NVIDIA's SOMA skeleton for a build, without its meshes. Joint positions are a weighted sum of mesh points, mesh points are a straight line in the 128 body numbers, and so are the sums each bone's turn is worked out from.
So four small tables give exactly what the 52 MB of files give; only the last step (the nearest turn to a 3x3 sum) is not a straight line.  -> skeleton.safetensors (Apache-2.0, as SOMA)
  rest (129, 78, 3) joint positions, m | sums (129, S, 3, 3) and first, second (129, S, 3): for each of the S bones that have children, sum of new x old mesh points round the joint, and the first two points
In every table row 0 is the average body and rows 1..128 are what one unit of each body number adds."""
import os, torch, numpy as np; from pathlib import Path; from safetensors.torch import save_file, load_file
T = Path(os.environ['GEMX_TRIAL']); S = T / 'step2'; torch.set_grad_enabled(False)
from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
soma = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=str(T / 'assets/soma'), device='cpu', lod='xlo', mode='warp', apply_correctives=False, enable_procedural_transforms=True, procedural_reference='runtime')).runtime
st, im = soma.xlo_skeleton_transfer, soma.identity_model; D = torch.float64
eye = torch.cat([torch.zeros(1, 128), torch.eye(128)]); X = im.get_rest_shape(eye).to(D); unit = (im(eye[:1]).to(D).flatten() @ X[0].flatten()) / (X[0].flatten() @ X[0].flatten()); unit = round(float(unit), 6); print('unit', unit); X = X * unit; X[1:] -= X[0].clone()
W = st.sparse_rbf_matrix.to_dense().to(D); rest = torch.einsum('jv,kvc->kjc', W, X); js = st._warp_stage1_joint_indices; cnt = st._warp_stage1_counts.tolist(); vid = st._warp_stage1_skinned_vids_flat; old = st._warp_stage1_skinned_orig_centered.to(D)
sums, first, second, o1, o2 = [], [], [], [], []; a = 0
for j, c in zip(js.tolist(), cnt): p = X[:, vid[a:a + c]] - rest[:, j][:, None]; o = old[a:a + c]; sums.append(torch.einsum('kvi,vj->kij', p, o)); first.append(p[:, 0]); second.append(p[:, 1]); o1.append(o[0]); o2.append(o[1]); a += c
print('mesh points', X.shape[1], 'bones fitted', len(js), 'frozen', len(st._warp_frozen_joints) if st._warp_frozen_joints is not None else 0, 'method', st.rotation_method, 'inverse lbs skipped', st.skip_inverse_lbs, 'points a bone', min(cnt), max(cnt))
bw = st.bind_world_transforms.to(D); ref = load_file(S / 'ref/fixed.safetensors')
i60 = soma.bone_scale_public_joint_indices.cpu()
t = {'rest': rest, 'sums': torch.stack(sums, 1), 'first': torch.stack(first, 1), 'second': torch.stack(second, 1), 'old_first': torch.stack(o1), 'old_second': torch.stack(o2), 'old_rest': bw[:, :3, 3], 'old_turn': bw[:, :3, :3]}
t = {k: v.float() for k, v in t.items()} | {'fitted': js.int(), 'parents': torch.tensor(st.joint_parent_ids).int(), 'scaled': i60.int(), 'orient': ref['reference_orient'].clone(), 'back_orient': ref['source_joint_orient'].clone()}
save_file({k: v.contiguous().clone() for k, v in t.items()}, S / 'skeleton.safetensors', metadata={'source': 'nvidia SOMA-X body files, SOMA_neutral.npz and SOMA_template_rig.usda, py-soma-x 0.3.3, reference pose 0.2.0', 'license': 'Apache-2.0'})
print({k: tuple(v.shape) for k, v in t.items()}, 'size', (S / 'skeleton.safetensors').stat().st_size); print('the two orients equal', float((t['orient'] - t['back_orient']).abs().max()), 'parent_t', float((ref['source_joint_orient'][t['parents'].long()].mT - ref['source_joint_orient_parent_t']).abs().max()))
# try them against the reference, in 64 bits
def near(H):
    U, s, V = torch.linalg.svd(H); d = torch.sign(torch.linalg.det(U @ V)); assert (torch.linalg.det(H) > 0).all(), 'reflected'; return U @ torch.diag_embed(torch.stack([d * 0 + 1, d * 0 + 1, d], -1)) @ V, float((torch.linalg.det(H).abs() / H.abs().sum(-1).amax(-1) ** 3).min())
def normal(p, q, a, b): n, m = torch.linalg.cross(p, q), torch.linalg.cross(a, b); return torch.einsum('...i,...j->...ij', n * p.norm(dim=-1, keepdim=True) / (n.norm(dim=-1, keepdim=True) + 1e-8), m * a.norm(dim=-1, keepdim=True) / (m.norm(dim=-1, keepdim=True) + 1e-8))
def arc(a, b): a, b = a / a.norm(), b / b.norm(); v = torch.linalg.cross(a, b); K = torch.tensor([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=D); return torch.eye(3, dtype=D) + K + K @ K / (1 + a @ b)
q = {k: v.to(D) for k, v in t.items() if v.is_floating_point()}; par = t['parents'].tolist(); kids = {j: [i for i, p in enumerate(par) if p == j and i != j] for j in range(78)}; worst = 0; vmin = 1
for f in sorted((S / 'ref').glob('*.safetensors')):
    if f.stem in ('fixed', 'builds'): continue
    r = load_file(f); b = torch.cat([torch.ones(1), r['w_identity_coeffs'][0].mean(0)]).to(D); at = lambda k: torch.tensordot(b, q[k], 1); pos = at('rest'); R, v = near(at('sums') + normal(at('first'), at('second'), q['old_first'], q['old_second'])); vmin = min(vmin, v); G = q['old_turn'].clone()
    for n, j in enumerate(js.tolist()):
        a = (q['old_rest'][kids[j]] - q['old_rest'][j]) @ R[n].T; c = pos[kids[j]] - pos[j]; A = arc(a[0], c[0]) if len(kids[j]) == 1 else near((c.T @ a + normal(c[0], c[1], a[0], a[1]))[None])[0][0]; G[j] = A @ R[n] @ q['old_turn'][j]
    for j in range(78):
        if not kids[j]: G[j] = G[par[j]]
    off = torch.stack([G[par[j]].T @ (pos[j] - pos[par[j]]) for j in range(78)]); e = (off - r['offsets_unscaled'][0].to(D))[2:].norm(dim=-1).max(); worst = max(worst, float(e))
    sc = torch.ones(78, dtype=D); sc[i60.long()] = r['scales60'][0].to(D); e2 = (off * sc[:, None] - r['offsets'][0].to(D))[2:].norm(dim=-1).max(); worst = max(worst, float(e2))
print(f'bone offsets against NVIDIA\'s over {len(list((S / "ref").glob("*.safetensors"))) - 2} clips: worst {1000 * worst:.5f} mm; flattest sum {vmin:.1e} (NVIDIA\'s special case starts below 1e-6)')
