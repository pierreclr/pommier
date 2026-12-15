# Revision 3: an open crown on thick limbs

The model looked at the render of revision 2 next to the photo again (its notes are in critique-2.md): the crown is one dense ball that hides the branches, and the trunk rises as a single pole. Apply the changes below. SPEC.md and REVISION-2.md still hold for everything not mentioned here: same files, same exported functions, same check commands, same rules (edit ONLY your own file, run your check command, fix until it passes, then stop).

## Agent A: `src/trunk.ts` (`npm run check:trunk`)
- Shorter bole: the trunk is 1.3 m tall (base radius 0.30, top radius 0.20), still leaning 4 degrees.
- At its top it splits into 3 or 4 thick limbs (radius 0.15 at the base, 0.07 at the end, 1.2 to 1.5 m long), spread evenly around the trunk, rising 45 to 60 degrees above horizontal.
- Each limb carries 2 branches starting at its end (radius 0.06 to 0.02, 0.9 to 1.3 m long, rising 20 to 40 degrees, turned about 35 degrees left and right of the limb's horizontal direction). So there are 6 or 8 branches: `tips` has one entry per branch end (6 to 9 entries, each between 1 m and 4.5 m high). No twigs any more.

## Agent B: `src/foliage.ts` (`npm run check:foliage`)
- An airy crown: 60 to 80 leaf clusters in all, smaller (radius 0.28 to 0.42), spread along and around each tip within 0.9 m (so gaps show the branches), never below y = 1.5.
- 40 to 50 apples in all, radius 0.11, still on the lower half of clusters at cluster radius + 0.03, never below y = 1.0, stem kept.

## Agent C: `src/main.ts` (`npm run check:main`)
- Replace the 60 round dark patches by 140 small irregular tufts: flat CircleGeometry with 5 segments, radius 0.06 to 0.16, colours mixed among 0x5d9c45, 0x9eb85c and 0x7fb069, random rotation around y, at y = 0.006, scattered within 8.5 m (seeded).
- Camera a little lower and closer so the limbs are visible under the crown: position (5.0, 2.4, 6.0), controls target (0, 2.0, 0).
