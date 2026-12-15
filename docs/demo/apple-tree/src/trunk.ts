import * as THREE from 'three';
import type { Trunk, Tip } from './types.ts';

/** Deterministic seeded pseudo-random generator (mulberry32). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Builds the trunk: a short, slightly leaning cylinder that splits at the top
 * into 3 or 4 thick limbs, each carrying 2 branches. Deterministic for a
 * given seed.
 */
export function createTrunk(seed = 1): Trunk {
  const rand = mulberry32(seed);
  const group = new THREE.Group();
  const tips: Tip[] = [];

  const bark = new THREE.MeshStandardMaterial({ color: 0x6b4a2b, roughness: 0.9 });

  // Trunk: tapered cylinder, base radius 0.30, top radius 0.20, 1.3 m tall,
  // base at y = 0, leaning 4 degrees around z.
  const trunkHeight = 1.3;
  const trunkLeanAngle = THREE.MathUtils.degToRad(4);
  const trunkGeo = new THREE.CylinderGeometry(0.2, 0.3, trunkHeight, 12, 1);
  const trunkMesh = new THREE.Mesh(trunkGeo, bark);
  trunkMesh.name = 'trunk';
  trunkMesh.rotation.z = trunkLeanAngle;
  trunkMesh.castShadow = true;
  // Position the mesh so the base (local y = -height/2) stays at world origin after rotation
  trunkMesh.position.set(
    -(trunkHeight / 2) * Math.sin(trunkLeanAngle),
    (trunkHeight / 2) * Math.cos(trunkLeanAngle),
    0
  );
  group.add(trunkMesh);

  // Limbs: 3 or 4 thick limbs starting at the top of the trunk, spread evenly
  // around it, rising 45 to 60 degrees above horizontal, 1.2 to 1.5 m long,
  // radius 0.15 at the base to 0.07 at the tip.
  const limbCount = 3 + Math.floor(rand() * 2); // 3 or 4

  // Compute the top of the leaning trunk by applying the same rotation.
  const trunkTopLocal = new THREE.Vector3(0, trunkHeight, 0);
  const trunkTop = trunkTopLocal.applyAxisAngle(new THREE.Vector3(0, 0, 1), trunkLeanAngle);

  for (let i = 0; i < limbCount; i++) {
    const limbAngle = (i / limbCount) * Math.PI * 2 + (rand() - 0.5) * 0.3;
    const limbLength = 1.2 + rand() * 0.3; // between 1.2 and 1.5 m
    const limbElevation = THREE.MathUtils.degToRad(45 + rand() * 15); // 45 to 60 degrees

    const limbHorizontal = new THREE.Vector3(Math.cos(limbAngle), 0, Math.sin(limbAngle));
    const limbDirection = new THREE.Vector3(
      limbHorizontal.x * Math.cos(limbElevation),
      Math.sin(limbElevation),
      limbHorizontal.z * Math.cos(limbElevation),
    ).normalize();

    const limbGeo = new THREE.CylinderGeometry(0.07, 0.15, limbLength, 8, 1);
    const limbMesh = new THREE.Mesh(limbGeo, bark);
    limbMesh.name = 'limb';
    limbMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), limbDirection);
    limbMesh.position.copy(trunkTop).addScaledVector(limbDirection, limbLength / 2);
    limbMesh.castShadow = true;
    group.add(limbMesh);

    // Branches: 2 per limb, starting at the limb's end, turned about 35 degrees
    // left and right of the limb's horizontal direction, rising 20 to 40 degrees,
    // 0.9 to 1.3 m long, radius 0.06 to 0.02.
    const limbEnd = trunkTop.clone().addScaledVector(limbDirection, limbLength);

    for (let j = 0; j < 2; j++) {
      const turn = (j === 0 ? -35 : 35) * THREE.MathUtils.degToRad(1) + (rand() - 0.5) * 0.15;
      const branchAngle = limbAngle + turn;
      const branchLength = 0.9 + rand() * 0.4; // between 0.9 and 1.3 m
      const branchElevation = THREE.MathUtils.degToRad(20 + rand() * 20); // 20 to 40 degrees

      const branchHorizontal = new THREE.Vector3(Math.cos(branchAngle), 0, Math.sin(branchAngle));
      const branchDirection = new THREE.Vector3(
        branchHorizontal.x * Math.cos(branchElevation),
        Math.sin(branchElevation),
        branchHorizontal.z * Math.cos(branchElevation),
      ).normalize();

      const geo = new THREE.CylinderGeometry(0.02, 0.06, branchLength, 8, 1);
      const mesh = new THREE.Mesh(geo, bark);
      mesh.name = 'branch';
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), branchDirection);
      mesh.position.copy(limbEnd).addScaledVector(branchDirection, branchLength / 2);
      mesh.castShadow = true;
      group.add(mesh);

      tips.push({
        position: limbEnd.clone().addScaledVector(branchDirection, branchLength),
        direction: branchDirection,
      });
    }
  }

  return { group, tips };
}