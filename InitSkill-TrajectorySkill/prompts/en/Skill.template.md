# Multi-Reference Topology Optimization Initialization Skill

Generate an iteration-0 density recipe for SIMP/OC for the current case. Use only the current case's loads, supports, target volume fraction, available reference fields, and FE prefixes provided for this round.

First align the boundary conditions and all field summaries in a common coordinate frame. Recipe coordinates are normalized `[x,y]`, with the origin at the bottom left. The first row of each 8×8 summary represents the bottom of the design domain. The two force components are along the x and y axes, respectively. Assess thin connections only to the extent supported by the resolution of the available summaries.

## Fixed priors

1. Use the location and direction of each load and the constrained directions of the supports to check how loads enter the main load path, where paths merge, and which supports carry them. When making a local edit, also check how the other loads enter the structure.
2. Balance material additions and removals at the fixed target volume. When adding material locally, consider where material can be released, and protect existing continuous load paths and necessary branches. Where resolution permits, use the filtered density to check thin connections.
3. Principal stress trajectories can suggest branch directions. Strain energy and sensitivity hotspots can identify regions worth inspecting. Use local density, connection endpoints, and neighboring load paths to decide whether an edit is justified.
4. Use the short-run compliance curve to diagnose the current candidate, and use density and spatial feedback to locate possible edits. A short-run lead may reverse by the end of the solve. Submit a new iteration-0 recipe each time.

## Reference selection

**Use for candidates 1, 2, and 3.** Choose one available reference for the current case as `base`. Check which load-entry and support connections it already provides, then identify any missing segment that another reference can supply. If multiple rules apply, prioritize the actual loads, supports, and existing continuous load paths. Prefer the recommendation whose conditions fit the current case more closely and whose edit is more localized.

{{reference_rules}}

## Layout editing

**Use for candidates 1, 2, and 3.** State one local observation and where it occurs, then choose one primary edit objective, such as improving a load-entry connection, a junction near a support, or a specific alternative branch. Use `regions` to inherit a local layout from another reference when it provides useful material. Use `links` to connect two identifiable endpoints. Use `patches` to increase or decrease density locally. Preserve regions with an established load-bearing role that are outside the current edit objective.

Select the smallest reasonable `strength` that can express the edit. This value sets the upper limit on material relocation. If no edit location is well supported, retain an available reference and leave the three edit lists empty.

{{layout_rules}}

## Feedback-based revision

**Use on candidate 2 with its available prior prefix and on candidate 3 with its available prior prefixes.** If all prefixes are invalid or unavailable, or when producing candidate 1, use the preceding two sections and the previously visible recipes to look for a reasonable alternative layout.

1. Match each prefix to the candidate recipe that produced it. If two prefixes are valid, first compare their C30 values for the same case. If both provide C20, also compare their relative compliance decreases over the last 10 iterations, `(C20−C30)/C20`. If only one prefix is valid, use its own trend. If only scalar compliance is available, use it to assess progress and use the reference layouts and boundary conditions to justify any edit location.
2. Compare the energy or sensitivity summary with `density30` at the same location. Check whether the hotspot lies on an existing main load path or near a potentially weak load-entry connection or junction. State the observation before proposing an edit. When the summary is too coarse, describe the location only as precisely as the identifiable region permits.
3. Build a new iteration-0 recipe from the original reference fields. Review which locations the previous candidates changed. When exploring, prioritize another connection with a clear load-bearing role or inherit a useful segment from another reference. If the short-run improvement is unclear, provide an additional reason to revisit the same location or choose a different edit objective.

{{feedback_rules}}

Submit the recipe using the current interface. In `reason`, briefly state the basis for choosing the reference, the main edit, and the load paths it protects. When FE feedback is available, you may mention one piece of feedback that informed the edit.
