// Step 5's gate, the other half: clips opened by three-vrm on an avatar, and held against VRM Animation's schemas.
//   node clip_three.mjs --modules node_modules --schema folder --vrm avatar.vrm --swift folder --python folder --numbers folder
// Nothing is drawn (Node has no WebGL): textures are blank. Bones and animation are three-vrm's own. For every key: where Swift's clip puts the avatar's
// bones against Python's clip, and how each bone is turned against gemx's own numbers.
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith('--') ? [...a, [x.slice(2), all[i + 1]]] : a), []));
const mod = path.resolve(args.modules), load = (p) => import(pathToFileURL(path.join(mod, p)).href), version = (p) => JSON.parse(fs.readFileSync(path.join(mod, p, 'package.json'))).version;
const THREE = await load('three/build/three.module.js'), { GLTFLoader } = await load('three/examples/jsm/loaders/GLTFLoader.js');
const { VRMLoaderPlugin } = await load('@pixiv/three-vrm/lib/three-vrm.module.js'), { VRMAnimationLoaderPlugin, createVRMAnimationClip, VRMLookAtQuaternionProxy } = await load('@pixiv/three-vrm-animation/lib/three-vrm-animation.module.js');
const Ajv = createRequire(path.join(mod, 'x.js'))('ajv'), ajv = new (Ajv.default ?? Ajv)({ strict: false, validateSchema: false, allErrors: true });
for (const n of ['glTFProperty.schema.json', 'glTFid.schema.json', 'extension.schema.json', 'extras.schema.json']) ajv.addSchema({ $id: n }, n); // glTF's own: they only allow extensions and extras
for (const f of fs.readdirSync(args.schema)) { const { $schema, id, ...s } = JSON.parse(fs.readFileSync(path.join(args.schema, f))); ajv.addSchema({ ...s, $id: f }, f); }
const valid = ajv.getSchema('VRMC_vrm_animation.schema.json');

const loader = new GLTFLoader(); loader.register(() => ({ name: 'blank', loadTexture: () => Promise.resolve(new THREE.Texture()) })); loader.register((p) => new VRMLoaderPlugin(p)); loader.register((p) => new VRMAnimationLoaderPlugin(p));
const parse = (f) => new Promise((ok, no) => { const b = fs.readFileSync(f); loader.parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), '', ok, no); });
const { vrm } = (await parse(args.vrm)).userData; const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt); proxy.name = 'look'; vrm.scene.add(proxy);
const said = []; for (const k of ['warn', 'error']) { const was = console[k]; console[k] = (...a) => { said.push(a.join(' ')); was(...a); }; }
console.log(`three ${version('three')}, three-vrm ${version('@pixiv/three-vrm')}, three-vrm-animation ${version('@pixiv/three-vrm-animation')}; ${path.basename(args.vrm)}, hips at ${vrm.humanoid.normalizedRestPose.hips.position[1].toFixed(3)} m`);
const JOINT = { hips: 0, spine: 1, chest: 2, upperChest: 3, head: 6 }; ['left', 'right'].forEach((s, i) => { ['Shoulder', 'UpperArm', 'LowerArm', 'Hand'].forEach((b, k) => (JOINT[s + b] = [11, 39][i] + k)); ['UpperLeg', 'LowerLeg', 'Foot', 'Toes'].forEach((b, k) => (JOINT[s + b] = [67, 72][i] + k)); });
function numbers(f) { const b = fs.readFileSync(f), n = Number(b.readBigUInt64LE(0)), t = JSON.parse(b.subarray(8, 8 + n)).turns, at = 8 + n + t.data_offsets[0]; return (frame, j) => Array.from({ length: 9 }, (_, i) => b.readDoubleLE(at + 8 * (9 * (77 * frame + j) + i))); }
async function play(file, see) {
  const g = await parse(file), a = g.userData.vrmAnimations; if (a?.length !== 1) throw new Error(`${file}: ${a?.length} animations`);
  vrm.humanoid.resetNormalizedPose(); const clip = createVRMAnimationClip(a[0], vrm), mixer = new THREE.AnimationMixer(vrm.scene), action = mixer.clipAction(clip); action.setLoop(THREE.LoopOnce, 1); action.clampWhenFinished = true; action.play();
  const times = clip.tracks[0].times; for (let k = 0; k < times.length; k++) { mixer.setTime(times[k]); vrm.update(0); vrm.scene.updateMatrixWorld(true); see(k); }
  mixer.stopAllAction(); mixer.uncacheRoot(vrm.scene); return { json: g.parser.json, keys: times.length };
}
// three-vrm leaves out the turn of a bone the avatar doesn't have, so everything above it is turned otherwise than in the clip, whoever wrote it: not compared
const all = [...Object.keys(JOINT), 'neck'], has = (b) => !!vrm.humanoid.getRawBoneNode(b), lacks = all.filter((b) => !has(b)), up = { spine: 'hips', chest: 'spine', upperChest: 'chest', neck: 'upperChest', head: 'neck', leftShoulder: 'upperChest', rightShoulder: 'upperChest', leftUpperLeg: 'hips', rightUpperLeg: 'hips' };
for (const s of ['left', 'right']) for (const [a, b] of [['UpperArm', 'Shoulder'], ['LowerArm', 'UpperArm'], ['Hand', 'LowerArm'], ['LowerLeg', 'UpperLeg'], ['Foot', 'LowerLeg'], ['Toes', 'Foot']]) up[s + a] = s + b;
const whole = (b) => { for (let a = b; a; a = up[a]) if (!has(a)) return false; return true; }; if (lacks.length) console.log(`the avatar has no ${lacks.join(', ')}: turns compared for ${all.filter(whole).length} bones`);
const bones = all.filter(has), v = new THREE.Vector3(), q = new THREE.Quaternion(), want = new THREE.Quaternion(), m = new THREE.Matrix4(); let missed = 0, far = 0, bent = 0, keys = 0, clips = 0;
for (const f of fs.readdirSync(args.swift).filter((x) => x.endsWith('.vrma')).sort()) {
  const n = f.slice(0, -5), seen = [], turns = numbers(path.join(args.numbers, `${n}.safetensors`)); let apart = 0, off = 0;
  const { json, keys: k } = await play(path.join(args.swift, f), (t) => { seen.push(bones.map((b) => vrm.humanoid.getRawBoneNode(b).getWorldPosition(new THREE.Vector3())));
    for (const b of bones) if (b !== 'neck' && whole(b)) { const r = turns(t, JOINT[b]); want.setFromRotationMatrix(m.set(r[0], r[1], r[2], 0, r[3], r[4], r[5], 0, r[6], r[7], r[8], 0, 0, 0, 0, 1)); vrm.humanoid.getNormalizedBoneNode(b).getWorldQuaternion(q); const d = Math.hypot(q.x - want.x, q.y - want.y, q.z - want.z, q.w - want.w), e = Math.hypot(q.x + want.x, q.y + want.y, q.z + want.z, q.w + want.w); off = Math.max(off, (4 * Math.asin(Math.min(1, Math.min(d, e) / 2)) * 180) / Math.PI); } });
  await play(path.join(args.python, f), (t) => bones.forEach((b, i) => { apart = Math.max(apart, 1000 * vrm.humanoid.getRawBoneNode(b).getWorldPosition(v).distanceTo(seen[t][i])); }));
  const wrong = valid(json.extensions.VRMC_vrm_animation) ? [] : valid.errors.map((e) => `${e.instancePath} ${e.message}`), bad = !(apart <= 0.1) || !(off <= 0.01) || wrong.length; missed += bad ? 1 : 0; far = Math.max(far, apart); bent = Math.max(bent, off); keys += k; clips++;
  if (bad) console.log(`MISSED ${n}: ${apart.toExponential(1)} mm from Python's, turns off ${off.toExponential(1)} deg ${wrong.join('; ')}`);
}
const strict = !valid({ humanoid: { humanBones: { hips: {} } } }); // the schemas do refuse something
console.log(`${clips} clips, ${keys} keys, ${bones.length} bones: at most ${far.toExponential(1)} mm from Python's clip, turns within ${bent.toExponential(1)} deg of gemx's numbers; schemas ${strict ? 'checked' : 'NOT CHECKED'}; ${said.length} warnings; ${missed} missed`);
process.exit(missed || said.length || !strict ? 1 : 0);
