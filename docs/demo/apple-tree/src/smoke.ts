// Runs the tree code without a browser: builds the trunk and the foliage, animates a few frames,
// and checks what the specification promises. Exit code 1 on the first failure.
import * as THREE from 'three';
import { createTrunk } from '../src/trunk.ts';
import { createFoliage, sway } from '../src/foliage.ts';

function fail(message: string): never { console.error('SMOKE FAILED: ' + message); process.exit(1); }
function meshes(root: THREE.Object3D): THREE.Mesh[] {
  const found: THREE.Mesh[] = [];
  root.traverse((o) => { if ((o as THREE.Mesh).isMesh) found.push(o as THREE.Mesh); });
  return found;
}

const part = process.argv[2] ?? 'all';
// The foliage check alone uses fixed tips, so it does not depend on the trunk being finished.
const fixedTips = Array.from({ length: 8 }, (_, i) => {
  const a = (i / 8) * Math.PI * 2;
  return { position: new THREE.Vector3(Math.cos(a) * 1.2, 2.6 + (i % 3) * 0.3, Math.sin(a) * 1.2), direction: new THREE.Vector3(Math.cos(a), 0.5, Math.sin(a)).normalize() };
});
let tips = fixedTips;
if (part !== 'foliage') {
const trunk = createTrunk(1);
if (!(trunk.group instanceof THREE.Group)) fail('createTrunk().group is not a THREE.Group');
if (trunk.tips.length < 6 || trunk.tips.length > 9) fail(`expected 6 to 9 tips, got ${trunk.tips.length}`);
for (const tip of trunk.tips) {
  if (Math.abs(tip.direction.length() - 1) > 1e-3) fail('a tip direction is not normalised');
  if (tip.position.y < 1 || tip.position.y > 4.5) fail(`a tip is at height ${tip.position.y.toFixed(2)}, expected between 1 and 4.5 m`);
}
const again = createTrunk(1);
if (again.tips[0]!.position.distanceTo(trunk.tips[0]!.position) > 1e-9) fail('createTrunk is not deterministic for a given seed');
if (meshes(trunk.group).some((m) => !m.castShadow)) fail('a trunk mesh does not cast shadows');
if (meshes(trunk.group).length < 7) fail('the trunk group needs a trunk mesh and at least 6 branch meshes');
// Review of revision 3: limbs must start where the leaning trunk really ends.
trunk.group.updateMatrixWorld(true);
const bole = meshes(trunk.group).find((m) => m.name === 'trunk');
if (!bole) fail('the trunk mesh must be named "trunk"');
const limbs = meshes(trunk.group).filter((m) => m.name === 'limb');
if (limbs.length < 3 || limbs.length > 4) fail(`expected 3 or 4 meshes named "limb", got ${limbs.length}`);
const height = (bole.geometry as THREE.CylinderGeometry).parameters.height;
const top = bole.localToWorld(new THREE.Vector3(0, height / 2, 0));
const foot = bole.localToWorld(new THREE.Vector3(0, -height / 2, 0));
if (Math.abs(foot.y) > 0.02 || Math.hypot(foot.x, foot.z) > 0.02) fail(`the trunk's base is at (${foot.x.toFixed(2)}, ${foot.y.toFixed(2)}, ${foot.z.toFixed(2)}), it must stay at the origin while the trunk leans`);
for (const limb of limbs) {
  const length = (limb.geometry as THREE.CylinderGeometry).parameters.height;
  const start = limb.localToWorld(new THREE.Vector3(0, -length / 2, 0));
  if (start.distanceTo(top) > 0.05) fail(`a limb starts ${start.distanceTo(top).toFixed(2)} m away from the top of the trunk (top is at ${top.x.toFixed(2)}, ${top.y.toFixed(2)}, ${top.z.toFixed(2)})`);
}
tips = trunk.tips;
console.log(`trunk ok: ${trunk.tips.length} branches`);
}
if (part !== 'trunk') {

// Review of revision 3: the counts must hold for any number of tips the trunk may return.
for (const count of [6, 7, 9]) {
  const some = Array.from({ length: count }, (_, i) => fixedTips[i % fixedTips.length]!);
  const made = meshes(createFoliage(some, 3));
  const l = made.filter((m) => m.name === 'leaves').length, a = made.filter((m) => m.name === 'apple').length;
  if (l < 60 || l > 80 || a < 40 || a > 50) fail(`with ${count} tips: ${l} leaf clusters and ${a} apples, expected 60 to 80 and 40 to 50 whatever the number of tips`);
}
const materials = new Set(meshes(createFoliage(tips, 1)).filter((m) => m.name === 'leaves').map((m) => m.material));
if (materials.size > 5) fail(`${materials.size} leaf materials: share one material per colour (5 at most)`);
const foliage = createFoliage(tips, 1);
if (!(foliage instanceof THREE.Group)) fail('createFoliage() is not a THREE.Group');
const all = meshes(foliage);
const apples = all.filter((m) => m.name === 'apple');
const leaves = all.filter((m) => m.name === 'leaves');
if (apples.length < 40 || apples.length > 50) fail(`expected 40 to 50 meshes named "apple", got ${apples.length}`);
if (apples.some((m) => m.getWorldPosition(new THREE.Vector3()).y < 1.0)) fail('an apple hangs below 1 m');
if (leaves.length < 60 || leaves.length > 80) fail(`expected 60 to 80 meshes named "leaves", got ${leaves.length}`);
if (leaves.length < 3 * tips.length) fail(`expected at least ${3 * tips.length} meshes named "leaves", got ${leaves.length}`);
if (all.some((m) => !m.castShadow)) fail('a foliage mesh does not cast shadows');
const box = new THREE.Box3().setFromObject(foliage);
if (box.min.y < 0.8) fail(`foliage goes down to y = ${box.min.y.toFixed(2)}, it must stay above 0.8 m`);
for (let frame = 0; frame < 5; frame++) sway(foliage, frame / 60);
for (const m of all) {
  if (![m.position.x, m.position.y, m.position.z, m.rotation.x, m.rotation.z].every(Number.isFinite)) fail('sway produced a non-finite position or rotation');
}
console.log(`foliage ok: ${leaves.length} leaf clusters, ${apples.length} apples`);
}
