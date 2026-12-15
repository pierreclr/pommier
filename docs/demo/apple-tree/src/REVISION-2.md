# Revision 2: closer to a real apple tree

The model compared a render of the current code with a photo of a real apple tree (its notes are in critique-1.md). Apply the changes below. SPEC.md still holds for everything not mentioned here: same files, same exported functions, same check commands, same rules (edit ONLY your own file, run your check command, fix until it passes, then stop).

## Agent A: `src/trunk.ts` (`npm run check:trunk`)
- Trunk: base radius 0.30, top radius 0.14, height 2.2, leaning slightly (rotate it 4 degrees around z).
- Still 6 to 9 branches, but longer (1.3 to 1.8 m) and rising 30 to 45 degrees above horizontal, so the crown is wider than tall.
- Add to the group one short side twig per branch (a thin cylinder 0.4 to 0.6 m long, radius 0.03 to 0.012, starting at 60 % of the branch, pointing outwards and upwards in a different direction). Twigs do NOT add tips: `tips` keeps exactly one entry per main branch.

## Agent B: `src/foliage.ts` (`npm run check:foliage`)
- Leaf colours lighter and more varied: pick each cluster's colour among 0x4caf50, 0x558b2f, 0x6fae3f, 0x7cb342 and 0x3f7d2c.
- 4 to 6 clusters per tip (radius 0.4 to 0.7), spread within 0.6 m of the tip, never below y = 1.5.
- 24 to 32 apples in all, radius 0.08, scattered all around the crown: each on the surface of a leaf cluster, in its lower half (random direction with a negative y component), at cluster radius + 0.03 from the cluster centre, never below y = 1.0. Keep the stem child. Names stay `leaves` and `apple`.

## Agent C: `src/main.ts` (`npm run check:main`)
- Fallen apples: 40 small spheres (radius 0.07, colours 0xb71c1c and 0xd84315 mixed) lying on the ground (y = 0.07) at random positions within 0.8 to 3.5 m of the trunk, deterministic (seeded pseudo-random function, not Math.random). They cast and receive shadows.
- Ground colour 0x6aa84f, plus 60 flat darker patches (CircleGeometry radius 0.15 to 0.4, colour 0x5d9c45, rotated flat, at y = 0.005) scattered within 8 m to break the uniform green.
- Warmer sun: directional light colour 0xfff1d6, intensity 2.2, position (6, 9, 4).
