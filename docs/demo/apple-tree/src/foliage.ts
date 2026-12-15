import * as THREE from 'three';
import type { Tip } from './types.ts';

/** Small seeded PRNG (mulberry32) so the foliage is deterministic. */
function makeRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Builds the apple tree foliage: leaf clusters around the branch tips, plus apples. */
export function createFoliage(tips: Tip[], seed = 1): THREE.Group {
  const rand = makeRandom(seed);
  const group = new THREE.Group();
  group.name = 'foliage';

  // Five shared leaf materials, created once.
  const leafColors = [0x4caf50, 0x558b2f, 0x6fae3f, 0x7cb342, 0x3f7d2c];
  const leafMaterials = leafColors.map(
    (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.8, flatShading: true }),
  );

  const appleMaterial = new THREE.MeshStandardMaterial({
    color: 0xc62828,
    roughness: 0.4,
  });
  const stemMaterial = new THREE.MeshStandardMaterial({
    color: 0x3b2a1a,
    roughness: 0.9,
  });

  // Choose the totals first, then distribute them over the tips, so the
  // totals hold for ANY number of tips from 6 to 9.
  const totalClusters = 60 + Math.floor(rand() * 21); // 60 to 80
  const totalApples = 40 + Math.floor(rand() * 11); // 40 to 50

  const tipCount = tips.length;
  const clustersPerTip: number[] = [];
  const applesPerTip: number[] = [];

  // Distribute clusters: start with a base, then add random extras until we hit the total.
  const baseClusters = Math.floor(totalClusters / tipCount);
  let clustersLeft = totalClusters - baseClusters * tipCount;
  for (let i = 0; i < tipCount; i++) {
    let c = baseClusters;
    if (clustersLeft > 0) {
      const extra = Math.min(clustersLeft, 1 + Math.floor(rand() * 3));
      c += extra;
      clustersLeft -= extra;
    }
    clustersPerTip.push(c);
  }

  // Distribute apples: start with a base, then add random extras until we hit the total.
  const baseApples = Math.floor(totalApples / tipCount);
  let applesLeft = totalApples - baseApples * tipCount;
  for (let i = 0; i < tipCount; i++) {
    let a = baseApples;
    if (applesLeft > 0) {
      const extra = Math.min(applesLeft, 1 + Math.floor(rand() * 3));
      a += extra;
      applesLeft -= extra;
    }
    applesPerTip.push(a);
  }

  let tipIndex = 0;
  for (const tip of tips) {
    const clusters = clustersPerTip[tipIndex]!;
    const apples = applesPerTip[tipIndex]!;
    tipIndex++;

    const centres: THREE.Vector3[] = [];
    const radii: number[] = [];

    for (let c = 0; c < clusters; c++) {
      const radius = 0.28 + rand() * 0.14; // 0.28 to 0.42

      // Cluster centre: within 0.9 m of the tip, never below y = 1.5.
      const centre = new THREE.Vector3(
        tip.position.x + (rand() - 0.5) * 1.2,
        Math.max(tip.position.y + (rand() - 0.5) * 0.7, 1.5 + radius),
        tip.position.z + (rand() - 0.5) * 1.2,
      );
      centres.push(centre);
      radii.push(radius);

      const material = leafMaterials[Math.floor(rand() * leafMaterials.length)]!;

      const leaves = new THREE.Mesh(new THREE.IcosahedronGeometry(radius, 1), material);
      leaves.name = 'leaves';
      leaves.position.copy(centre);
      leaves.castShadow = true;
      leaves.userData.phase = rand() * Math.PI * 2;
      group.add(leaves);
    }

    // Apples: scattered all around the crown, on the lower half of each cluster.
    for (let a = 0; a < apples; a++) {
      const c = a % clusters;
      const centre = centres[c]!;
      const radius = radii[c]!;

      // Random direction with a negative y component (lower half).
      const theta = rand() * Math.PI * 2;
      const phi = Math.PI / 2 + rand() * Math.PI / 2; // 90 to 180 degrees (lower hemisphere)
      const dir = new THREE.Vector3(
        Math.sin(phi) * Math.cos(theta),
        Math.cos(phi),
        Math.sin(phi) * Math.sin(theta),
      );
      const offset = dir.multiplyScalar(radius + 0.03);

      const apple = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 10), appleMaterial);
      apple.name = 'apple';
      apple.position.copy(centre).add(offset);
      apple.position.y = Math.max(apple.position.y, 1.0 + 0.11);
      apple.castShadow = true;

      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.06, 6), stemMaterial);
      stem.position.y = 0.11 + 0.03;
      stem.castShadow = true;
      apple.add(stem);
      group.add(apple);
    }
  }

  return group;
}

/** Rotates each leaf cluster by a few degrees, smoothly, around x and z. */
export function sway(group: THREE.Group, time: number): void {
  group.traverse((o) => {
    if ((o as THREE.Mesh).isMesh && o.name === 'leaves') {
      const phase = typeof o.userData.phase === 'number' ? (o.userData.phase as number) : 0;
      o.rotation.x = Math.sin(time * 1.3 + phase) * 0.06;
      o.rotation.z = Math.cos(time * 1.1 + phase) * 0.06;
    }
  });
}