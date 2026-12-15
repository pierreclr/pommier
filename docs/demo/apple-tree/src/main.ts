import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createTrunk } from './trunk.ts';
import { createFoliage, sway } from './foliage.ts';

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xbfe3ff);
scene.fog = new THREE.Fog(0xbfe3ff, 12, 30);

const camera = new THREE.PerspectiveCamera(
  45,
  window.innerWidth / window.innerHeight,
  0.1,
  100,
);
camera.position.set(5.0, 2.4, 6.0);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 2.0, 0);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.4;
controls.zoomSpeed = 0.6;
controls.minDistance = 4;
controls.maxDistance = 14;
controls.maxPolarAngle = Math.PI / 2 - 0.05;

const ground = new THREE.Mesh(
  new THREE.CircleGeometry(9, 64),
  new THREE.MeshStandardMaterial({ color: 0x6aa84f, roughness: 1 }),
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

// --- Seeded pseudo-random function (mulberry32) ---
function mulberry32(a: number): () => number {
  return () => {
    a |= 0; a = a + 0x6d2b79f5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(42);

// --- Soft contact shadow under the trunk ---
const contactShadow = new THREE.Mesh(
  new THREE.CircleGeometry(0.6, 32),
  new THREE.MeshBasicMaterial({
    color: 0x000000,
    transparent: true,
    opacity: 0.18,
    depthWrite: false,
  }),
);
contactShadow.rotation.x = -Math.PI / 2;
contactShadow.position.y = 0.008;
scene.add(contactShadow);

// --- 140 small irregular tufts on the ground ---
const tuftColors = [0x5d9c45, 0x9eb85c, 0x7fb069];
const tuftGeo = new THREE.CircleGeometry(1, 5);
for (let i = 0; i < 140; i++) {
  const r = 0.06 + rand() * 0.10;
  const dist = 0.8 + rand() * 7.7;
  const angle = rand() * Math.PI * 2;
  const mat = new THREE.MeshStandardMaterial({
    color: tuftColors[i % 3],
    roughness: 1,
  });
  const tuft = new THREE.Mesh(tuftGeo, mat);
  tuft.scale.set(r, r, 1);
  tuft.position.set(Math.cos(angle) * dist, 0.006, Math.sin(angle) * dist);
  tuft.rotation.x = -Math.PI / 2;
  tuft.rotation.z = rand() * Math.PI * 2;
  tuft.receiveShadow = true;
  scene.add(tuft);
}

// --- 40 fallen apples on the ground ---
const appleColors = [0xb71c1c, 0xd84315];
const appleGeo = new THREE.SphereGeometry(0.07, 12, 8);
for (let i = 0; i < 40; i++) {
  const dist = 0.8 + rand() * 2.7;
  const angle = rand() * Math.PI * 2;
  const mat = new THREE.MeshStandardMaterial({
    color: appleColors[i % 2],
    roughness: 0.4,
  });
  const apple = new THREE.Mesh(appleGeo, mat);
  apple.position.set(Math.cos(angle) * dist, 0.07, Math.sin(angle) * dist);
  apple.castShadow = true;
  apple.receiveShadow = true;
  scene.add(apple);
}

const hemi = new THREE.HemisphereLight(0xbfe3ff, 0x6aa84f, 0.6);
scene.add(hemi);

const sun = new THREE.DirectionalLight(0xfff1d6, 2.2);
sun.position.set(6, 9, 4);
sun.castShadow = true;
sun.shadow.camera.left = -6;
sun.shadow.camera.right = 6;
sun.shadow.camera.top = 6;
sun.shadow.camera.bottom = -6;
sun.shadow.camera.near = 1;
sun.shadow.camera.far = 25;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);

const trunk = createTrunk();
scene.add(trunk.group);

const foliage = createFoliage(trunk.tips);
scene.add(foliage);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop(() => {
  sway(foliage, performance.now() / 1000);
  controls.update();
  renderer.render(scene, camera);
});
