# Apple tree in Three.js, in TypeScript

A stylised 3D apple tree. Strict TypeScript, bundled with esbuild. Import Three.js as `import * as THREE from 'three';`.
Units: metres. Y is up. The tree stands at the origin on the ground plane y = 0.
Shared types are in `src/types.ts` (`Tip`, `Trunk`): read it, do not change it. Import local files with their `.ts` extension, types with `import type`.

Each agent writes ONLY its own file, replacing the stub, then runs its check command with the shell tool and fixes its file until the command passes. Do not edit package.json, tsconfig.json, scripts/, docs/index.html or another agent's file.

## Agent A: `src/trunk.ts`, check with `npm run check:trunk`
`export function createTrunk(seed = 1): Trunk`
- `group`: a brown trunk about 2 m tall (tapered cylinder, radius 0.22 at the base, its base at y = 0) and 6 to 9 branches, each one mesh. Branches start between 1.2 m and 1.9 m up the trunk, spread evenly around it (with a little random variation), point outwards and upwards (35 to 60 degrees above horizontal), are 1 to 1.6 m long and tapered (radius 0.07 to 0.02). A cylinder is built along Y: orient it with `quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction)` and place its centre at start + direction * length / 2.
- Material: MeshStandardMaterial, colour 0x6b4a2b, roughness 0.9. Every mesh has `castShadow = true`.
- `tips`: one per branch: `position` = start + direction * length (group coordinates), `direction` normalised.
- Deterministic: a small seeded pseudo-random function (for instance mulberry32), never Math.random.

## Agent B: `src/foliage.ts`, check with `npm run check:foliage`
`export function createFoliage(tips: Tip[], seed = 1): THREE.Group` and `export function sway(group: THREE.Group, time: number): void`
- Around every tip, 3 to 5 leaf clusters: meshes named exactly `leaves`, IcosahedronGeometry(radius 0.4 to 0.65, detail 1), MeshStandardMaterial with `flatShading: true`, colour between 0x3f7d2c and 0x6fae3f, centre within 0.45 m of the tip and never below y = 1.5.
- 12 to 18 apples in all: meshes named exactly `apple`, SphereGeometry(radius 0.09), colour 0xc62828, roughness 0.4. An apple must be VISIBLE from outside: put it on the lower outer surface of a leaf cluster (cluster centre + a mostly downward, slightly outward offset of the cluster radius + 0.05). Each apple has a child stem: thin dark cylinder 0.06 m long on top of it.
- Every mesh has `castShadow = true`. Deterministic with a seeded pseudo-random function.
- `sway`: rotates each `leaves` mesh by a few degrees around x and z as a smooth function of `time` (seconds) and of a per-mesh phase stored in `mesh.userData`; must never read a property of an undefined value (the tsconfig has `noUncheckedIndexedAccess`).

## Agent C: `src/main.ts`, check with `npm run check:main`
- Imports `createTrunk` from './trunk.ts' and `createFoliage, sway` from './foliage.ts', and `OrbitControls` from 'three/addons/controls/OrbitControls.js'.
- WebGLRenderer with antialias and shadow maps appended to document.body, full window, handles resize, pixel ratio capped at 2.
- Scene: background 0xbfe3ff, light fog, a circular ground (radius 9, colour 0x7fb069, receives shadows), HemisphereLight plus one DirectionalLight (the sun) casting shadows with a shadow camera wide enough for the tree (left/right/top/bottom of 6, map size 2048).
- PerspectiveCamera (fov 45) at (5.5, 3.2, 6.5), OrbitControls with target (0, 2.2, 0), damping, autoRotate (speed 0.6), min distance 4, max distance 14, max polar angle just under 90 degrees.
- Adds the trunk group and the foliage, then an animation loop (`renderer.setAnimationLoop`) calling `sway(foliage, seconds)`, `controls.update()` and render.

Keep each file under 160 lines. When your check command passes, stop.
