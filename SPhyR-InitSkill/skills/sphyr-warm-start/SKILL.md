---
name: sphyr-warm-start
description: Generate a 16 × 16 SPhyR density warm start for bilinear mapping to 64 × 64 for a META64 SIMP/OC case from its simultaneous loads, support constraints, and target volume fraction.
---

# SPhyR warm-start layout

Design the entire density field from the current loads, supports, and target volume fraction. Plan the layout at the scale of connected regions, then render it on the 16 × 16 grid. Coordinates start at the lower left and the first grid row is at the top. Loads and supports are specified at nodes, so connect to the adjacent material cells.

1. **Trace the loads to the reactions.** Use the signed `force_xy` values and `fixed_xy` to choose which support regions can provide the required reactions. An x-only restraint supplies an x reaction, and a y-only restraint supplies a y reaction. Check force and moment balance qualitatively. If a load needs reactions at separated supports, give it a continuous route to each relevant support region. A dense band that ends near a support still needs to reach the cells touching that support.
2. **Lay out the branches before setting their densities.** Give each distinct load point an entry branch. Where separated supports must share the reaction, consider a common entry region that fans out toward those supports. Where loads share a route to the same reactions, consider joining their branches into a common trunk. Keep separate routes where the load or reaction requirements differ. Give turns and junctions enough width for adjacent bands to overlap, and follow each band continuously as it changes direction. Before drawing the grid, trace a route from each loaded neighborhood through the planned junctions to its reaction regions.
3. **Spend the material budget on connections first.** Give clear routes and junctions higher density with gradual transitions. Keep some material along plausible alternative routes, especially when one branch would otherwise take most of a low volume budget. If there is a contiguous region outside the planned routes, entries, and junctions, consider making it a smooth lower-density pocket shaped by the surrounding paths. Keep moderate material there if thinning it would pinch off a branch or cut an alternate route. Use modest contrast where the path is uncertain. Avoid isolated dense islands and alternating cells. The program bilinearly interpolates the cell-centered grid to 64 × 64, then projects it to the requested volume fraction.

Return only the complete grid. Use labels `R01:` through `R16:` once each, in order, with 16 space-separated values per row. Write every value to one decimal place in `[0, 1]` and stop after row `R16`.
