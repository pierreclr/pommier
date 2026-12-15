import * as THREE from 'three';

/** The end of a branch, in the trunk group's local coordinates. `direction` is normalised. */
export interface Tip { position: THREE.Vector3; direction: THREE.Vector3; }
export interface Trunk { group: THREE.Group; tips: Tip[]; }
