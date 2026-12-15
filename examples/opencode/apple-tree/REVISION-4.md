# Revision 4: fixes from a code review

A reviewer read the code of revision 3 and the test was tightened. SPEC.md and REVISION-2.md and REVISION-3.md still hold for everything not mentioned here: same files, same exported functions, same check commands, same rules (edit ONLY your own file, run your check command, read its output, fix until it passes, then stop).

## Agent A: `src/trunk.ts` (`npm run check:trunk`)
- Name the meshes: the trunk mesh is named `trunk`, each thick limb `limb`, each branch `branch`.
- The trunk leans 4 degrees but must keep its base at the origin: rotate it around its base, not around its centre (for instance put the mesh in a pivot group at the origin and rotate the pivot, or compute the centre position from the lean).
- The limbs must start exactly at the real top of the leaning trunk. Compute that point from the same rotation you apply to the trunk (do not guess the sign): the test measures the distance between each limb's start and the trunk's top and allows 0.05 m.

## Agent B: `src/foliage.ts` (`npm run check:foliage`)
- The totals must hold for ANY number of tips from 6 to 9: 60 to 80 leaf clusters and 40 to 50 apples in all. Choose the totals first, then distribute them over the tips, instead of a fixed number per tip.
- Create the five leaf materials once and share them between clusters (5 materials at most).

## Agent C: `src/main.ts` (`npm run check:main`)
- Add a soft contact shadow under the trunk: a dark transparent CircleGeometry (radius 0.6, colour 0x000000, opacity 0.18, `depthWrite: false`) at y = 0.008.
- Slow the automatic rotation to 0.4 and add `controls.zoomSpeed = 0.6`.
